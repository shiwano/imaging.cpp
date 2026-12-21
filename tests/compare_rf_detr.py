import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import RfDetrForObjectDetection

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co"


@torch.inference_mode()
def reference(image):
    model = RfDetrForObjectDetection.from_pretrained(
        models / "Roboflow/rf-detr-nano", attn_implementation="eager"
    ).eval()
    resized = image.resize((384, 384), Image.Resampling.BILINEAR)
    x = torch.tensor(np.array(resized)).permute(2, 0, 1) / 255
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    output = model(pixel_values=((x - mean) / std)[None])
    scores, indices = output.logits.sigmoid().flatten().topk(300)
    detections = []
    for score, index in zip(scores.tolist(), indices.tolist()):
        if score <= 0.5:
            break
        center, size = output.pred_boxes[0, index // 91].chunk(2)
        extent = torch.tensor(image.size)
        lower = ((center - size / 2).clamp(0, 1) * extent).floor()
        upper = ((center + size / 2).clamp(0, 1) * extent).ceil()
        if (upper > lower).all():
            box = torch.cat([lower, upper]).int().tolist()
            detections.append(dict(box=box, class_id=index % 91, score=score))
    return detections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--sam", action="store_true")
    args = parser.parse_args()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    weights = models / "shiwano/rf-detr-gguf" / f"rf-detr-nano-{precision}.gguf"
    image = Image.open(args.image).convert("RGB")
    expected = reference(image)
    directory = root / "tests/reference" / f"{weights.stem}-{args.image.stem}-{args.backend}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "reference.json").write_text(json.dumps(expected, indent=2))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        image.save(path / "input.png")
        command = [cli, "-i", path / "input.png", "--backend", args.backend]
        subprocess.run([*command, "-m", weights, "-o", path], check=True)
        actual = json.loads((path / "detections.json").read_text())
        (directory / "detections.json").write_text(json.dumps(actual, indent=2))
        assert len(actual) == len(expected), (actual, expected)
        errors = []
        masks = []
        for i, detection in enumerate(actual):
            box = np.array(detection["box"])
            assert (box[:2] >= 0).all() and (box[2:] <= image.size).all()
            assert (box[:2] < box[2:]).all()
            assert 0.5 < detection["score"] <= (actual[i - 1]["score"] if i else 1)
            candidates = [d for d in expected if d["class_id"] == detection["class_id"]]
            match = min(candidates, key=lambda d: abs(box - d["box"]).max())
            expected.remove(match)
            errors.append([abs(box - match["box"]).max(), abs(detection["score"] - match["score"])])
            if args.sam:
                sam = models / "facebook/sam-vit-base" / f"sam-vit-base-{precision}.gguf"
                out = path / str(i)
                prompt = ",".join(map(str, box))
                subprocess.run([*command, "-m", sam, "-o", out, "--box", prompt], check=True)
                mask = Image.open(out / "mask.png")
                assert mask.size == image.size and mask.mode == "L"
                pixels = np.asarray(mask)
                assert pixels.any() and not any(np.array_equal(pixels, m) for m in masks)
                masks.append(pixels)
                mask.save(directory / f"mask-{i}.png")
        delta, score = np.max(errors or [[0, 0]], axis=0)
        print(directory.name, len(actual), f"max box error {delta}px, max score error {score:.7f}")
        assert delta <= max(2, max(image.size) * 0.005) and score < 0.03


if __name__ == "__main__":
    main()
