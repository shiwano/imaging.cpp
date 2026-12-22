import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import Sam3Config, Sam3Model

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co"
source = models / "facebook/sam3"


def load_model():
    config = json.loads((source / "config.json").read_text())["detector_config"]
    model = Sam3Model(Sam3Config.from_dict(config)).eval()
    with safe_open(source / "model.safetensors", framework="pt") as tensors:
        model.load_state_dict({
            name: tensors.get_tensor("detector_model." + name)
            for name in model.state_dict()
        })
    return model


@torch.inference_mode()
def compare(args):
    model = load_model()
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    tokenizer.no_padding()
    image = Image.open(args.image).convert("RGB")
    resized = image.resize((1008, 1008), Image.Resampling.BILINEAR)
    pixels = torch.tensor(np.array(resized)).permute(2, 0, 1)[None] / 127.5 - 1
    vision = model.vision_encoder(pixels)
    precision = "f16" if args.f16 else "f32"
    weights = models / f"shiwano/sam3-gguf/sam3-{precision}.gguf"
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    for index, prompt in enumerate(args.text or ["chair"]):
        ids = torch.tensor([tokenizer.encode(prompt).ids])
        output = model(vision_embeds=vision, input_ids=ids, attention_mask=torch.ones_like(ids))
        scores = (output.pred_logits.sigmoid() * output.presence_logits.sigmoid()).flatten()
        keep = scores.argsort(descending=True, stable=True)
        keep = keep[scores[keep] > args.threshold]
        boxes = output.pred_boxes[0, keep].clamp(0, 1) * torch.tensor(image.size * 2)
        boxes[:, :2] = boxes[:, :2].floor()
        boxes[:, 2:] = boxes[:, 2:].ceil()
        folder = root / "tests/reference" / f"sam3-{args.backend}-{precision}-{args.image.stem}-{index}"
        folder.mkdir(parents=True, exist_ok=True)
        for path in [folder / "detections.json", *folder.glob("mask_*.png")]:
            path.unlink(missing_ok=True)
        subprocess.run([cli, "-m", weights, "-i", args.image, "--text", prompt,
                        "--score-threshold", str(args.threshold), "--backend", args.backend,
                        "--threads", "10", "-o", folder], check=True)
        actual = json.loads((folder / "detections.json").read_text())
        print(prompt, len(keep), len(actual), scores.max().item(), actual[:1], flush=True)
        assert len(actual) == len(keep) == len(list(folder.glob("mask_*.png")))
        if not args.text:
            assert actual, "No chair detected. Use --text for a concept in the input image."
        for i, (item, query) in enumerate(zip(actual, keep)):
            mask = torch.nn.functional.interpolate(
                output.pred_masks[0, query].sigmoid()[None, None], image.size[::-1],
                mode="bilinear", align_corners=False
            )[0, 0].numpy() > 0.5
            data = np.array(Image.open(folder / f"mask_{i}.png"))
            assert data.shape == mask.shape and np.isin(data, [0, 255]).all()
            intersection = np.count_nonzero(mask & (data > 0))
            union = np.count_nonzero(mask | (data > 0))
            iou = intersection / union if union else 1
            error = abs(item["score"] - scores[query].item())
            edge = (boxes[i] - torch.tensor(item["box"])).abs().max().item()
            print(i, "score error", error, "box error", edge, "IoU", iou)
            assert item["class_id"] == 0 and error < 0.02 and edge <= 3 and iou >= 0.97


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--text", action="append")
    parser.add_argument("--threshold", type=float, default=0.5)
    torch.set_num_threads(10)
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
