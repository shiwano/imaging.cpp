import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from tokenizers import Tokenizer

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co"
sys.path.insert(0, str(root))
from scripts.convert.sam3_1 import load_detector


def load_model(source):
    transformers = importlib.import_module("transformers")
    config = json.loads((source / "config.json").read_text())["detector_config"]
    model = transformers.Sam3Model(transformers.Sam3Config.from_dict(config)).eval()
    if source.name == "sam3.1":
        state = load_detector(source / "sam3.1_multiplex.pt")
        # Independently extracted detector from facebook/sam3.1 at daa6319.
        digest = hashlib.sha256()
        for name, tensor in sorted(state.items()):
            digest.update(name.encode())
            digest.update(memoryview(tensor.contiguous().numpy()).cast("B"))
        assert (
            digest.hexdigest()
            == "c93cd8da969ede5a6f3f9a93fefdd2b4ba685041487837a22345783a3ac06376"
        )
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and set(missing) == {
            f"vision_encoder.neck.fpn_layers.3.proj{i}.{param}"
            for i in (1, 2)
            for param in ("weight", "bias")
        }
        return model
    with safe_open(source / "model.safetensors", framework="pt") as tensors:
        model.load_state_dict(
            {
                name: tensors.get_tensor("detector_model." + name)
                for name in model.state_dict()
            }
        )
    return model


def match_instances(candidates):
    assigned = {}

    def assign(rank, seen):
        for index in candidates[rank]:
            if index in seen:
                continue
            seen.add(index)
            if index not in assigned or assign(assigned[index], seen):
                assigned[index] = rank
                return True
        return False

    for rank in range(len(candidates)):
        assert assign(rank, set()), (
            f"No one-to-one match for reference detection {rank}"
        )
    return assigned


@torch.inference_mode()
def compare(args):
    source = models / "facebook" / args.model
    model = load_model(source)
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    tokenizer.no_padding()
    image = Image.open(args.image).convert("RGB")
    resized = image.resize((1008, 1008), Image.Resampling.BILINEAR)
    pixels = torch.tensor(np.array(resized)).permute(2, 0, 1)[None] / 127.5 - 1
    vision = model.vision_encoder(pixels)
    precision = "f16" if args.f16 else "f32"
    weights = models / f"shiwano/sam3-gguf/{args.model}-{precision}.gguf"
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    for index, prompt in enumerate(args.text or ["chair"]):
        ids = torch.tensor([tokenizer.encode(prompt).ids])
        output = model(
            vision_embeds=vision, input_ids=ids, attention_mask=torch.ones_like(ids)
        )
        scores = (
            output.pred_logits.sigmoid() * output.presence_logits.sigmoid()
        ).flatten()
        keep = scores.argsort(descending=True, stable=True)
        keep = keep[scores[keep] > args.threshold]
        boxes = output.pred_boxes[0, keep].clamp(0, 1) * torch.tensor(image.size * 2)
        boxes[:, :2] = boxes[:, :2].floor()
        boxes[:, 2:] = boxes[:, 2:].ceil()
        folder = (
            root
            / "tests/reference"
            / f"{args.model}-{args.backend}-{precision}-{args.image.stem}-{index}"
        )
        folder.mkdir(parents=True, exist_ok=True)
        for path in [folder / "detections.json", *folder.glob("mask_*.png")]:
            path.unlink(missing_ok=True)
        subprocess.run(
            [
                cli,
                "-m",
                weights,
                "-i",
                args.image,
                "--text",
                prompt,
                "--score-threshold",
                str(args.threshold),
                "--backend",
                args.backend,
                "--threads",
                "10",
                "-o",
                folder,
            ],
            check=True,
        )
        actual = json.loads((folder / "detections.json").read_text())
        print(
            prompt, len(keep), len(actual), scores.max().item(), actual[:1], flush=True
        )
        assert len(actual) == len(keep) == len(list(folder.glob("mask_*.png")))
        if not args.text:
            assert actual, (
                "No chair detected. Use --text for a concept in the input image."
            )
        assert all(a["score"] >= b["score"] for a, b in zip(actual, actual[1:]))
        assert all(item["class_id"] == 0 for item in actual)
        candidates = []
        for rank, query in enumerate(keep):
            mask = (
                torch.nn.functional.interpolate(
                    output.pred_masks[0, query].sigmoid()[None, None],
                    image.size[::-1],
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].numpy()
                > 0.5
            )
            matches = {}
            indices = range(len(actual)) if args.model == "sam3.1" else [rank]
            for i in indices:
                item = actual[i]
                error = abs(item["score"] - scores[query].item())
                edge = (boxes[rank] - torch.tensor(item["box"])).abs().max().item()
                if not (error < 0.02 and edge <= 3):
                    continue
                data = np.array(Image.open(folder / f"mask_{i}.png"))
                assert data.shape == mask.shape and np.isin(data, [0, 255]).all()
                intersection = np.count_nonzero(mask & (data > 0))
                union = np.count_nonzero(mask | (data > 0))
                iou = intersection / union if union else 1
                if iou >= 0.97:
                    matches[i] = error, edge, iou
            candidates.append(matches)
        for i, rank in sorted(match_instances(candidates).items()):
            error, edge, iou = candidates[rank][i]
            print(i, "score error", error, "box error", edge, "IoU", iou)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", choices=("sam3", "sam3.1"), default="sam3")
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--text", action="append")
    parser.add_argument("--threshold", type=float, default=0.5)
    torch.set_num_threads(10)
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
