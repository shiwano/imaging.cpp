import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from gguf_writer import save_gguf
from safetensors import safe_open
from sam3_1 import load_detector, load_tracker


def tokenizer(path):
    model = json.loads(path.read_text(encoding="utf-8"))["model"]
    vocab = model["vocab"]
    if (
        len(vocab) != 49408
        or vocab["<|startoftext|>"] != 49406
        or vocab["<|endoftext|>"] != 49407
    ):
        raise ValueError("Expected SAM 3 CLIP vocabulary")
    symbols = [
        vocab[chr(i) + suffix] for suffix in ("", "</w>") for i in range(33, 127)
    ]
    merges = [[vocab[a], vocab[b], vocab[a + b]] for a, b in model["merges"]]
    return {
        "sam3.symbols": np.array(symbols),
        "sam3.merges": np.array(merges).flatten(),
    }


def positions(out):
    for n in (24, 72):
        p = torch.arange(n * n)
        xy = torch.stack((p % n, p // n), -1) * (24 / n)
        angles = (xy[..., None] / (10000 ** (torch.arange(16) / 16))).flatten(1)
        angles = angles.repeat_interleave(2, -1)
        out[f"rope{n}.cos"] = angles.cos().unsqueeze(1)
        out[f"rope{n}.sin"] = angles.sin().unsqueeze(1)
    out["rotate"] = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    freq = 2 * math.pi / (10000 ** (torch.arange(64) / 64))
    out["freq"] = freq
    p = torch.arange(72 * 72)
    xy = torch.stack((p // 72, p % 72), -1)
    angles = (xy[..., None] + 1) / 72 * freq
    out["pos"] = torch.stack((angles.sin(), angles.cos()), -1).flatten(1)
    out["coords"] = torch.arange(72) / 72
    out["corners"] = torch.tensor([[1.0, -0.5], [1.0, 0.5]])
    out["causal"] = torch.full((32, 32), -1e9).triu(1)


def detector_tensors(path):
    if path.suffix == ".pt":
        yield from sorted(load_detector(path).items())
        return
    with safe_open(path, framework="pt") as state:
        for key in state.keys():
            if key.startswith("detector_model."):
                yield key.removeprefix("detector_model."), state.get_tensor(key)


def convert(path):
    out = {}
    for name, v in detector_tensors(path):
        if name.startswith(
            (
                "geometry_encoder.",
                "text_encoder.text_projection.",
                "vision_encoder.neck.fpn_layers.3.",
                "mask_decoder.semantic_projection.",
                "mask_decoder.pixel_decoder.conv_layers.2.",
                "mask_decoder.pixel_decoder.norms.2.",
            )
        ):
            continue
        name = name.replace("vision_encoder.backbone.", "vision.").replace(
            "vision_encoder.neck.fpn_layers.", "fpn."
        )
        name = name.replace("text_encoder.text_model.", "text.").replace(
            "embeddings.patch_embeddings.projection", "patch"
        )
        name = name.replace("detr_decoder.", "decoder.").replace(
            "detr_encoder.", "encoder."
        )
        if name == "vision.embeddings.position_embeddings":
            v = v.reshape(24, 24, 1024).repeat(3, 3, 1).flatten(0, 1)
        if ".scale_layers." in name and name.endswith(".weight"):
            v = v.permute(1, 2, 3, 0).flatten(0, 2)
        if name in (
            "decoder.presence_token.weight",
            "decoder.query_embed.weight",
            "decoder.reference_points.weight",
            "text.embeddings.position_embedding.weight",
        ):
            name = name.removesuffix(".weight")
        if name.startswith("mask_decoder.pixel_decoder.norms."):
            v = v.reshape(256, 1, 1)
        out[name] = v
    if "vision.layers.31.attention.q_proj.weight" not in out:
        raise ValueError("Expected facebook/sam3 model.safetensors")
    positions(out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.video and args.checkpoint.suffix != ".pt":
        parser.error("--video requires sam3.1_multiplex.pt")
    tensors = convert(args.checkpoint)
    if args.video:
        tensors.update(load_tracker(args.checkpoint))
    save_gguf(
        args.output,
        tensors,
        "sam3.1-video" if args.video else "sam3",
        args.f16,
        tokenizer(args.checkpoint.with_name("tokenizer.json")),
    )


if __name__ == "__main__":
    main()
