import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from gguf_writer import save_gguf


def convert(state):
    pos = state["embeddings.position_embeddings"]
    if pos.shape != (1, 1370, 384):
        raise ValueError("Expected DINOv2 Small")
    grid = pos[:, 1:].transpose(1, 2).reshape(1, 384, 37, 37)
    grid = F.interpolate(grid.float(), size=(16, 16), mode="bicubic", align_corners=False)
    out = {
        "pos_embed": torch.cat((pos[0, :1], grid.flatten(2)[0].T)),
        "cls_token": state["embeddings.cls_token"].flatten(),
    }
    for suffix in ("weight", "bias"):
        out[f"patch_embed.proj.{suffix}"] = state[f"embeddings.patch_embeddings.projection.{suffix}"]
        out[f"norm.{suffix}"] = state[f"layernorm.{suffix}"]
        for i in range(12):
            src = f"encoder.layer.{i}."
            dst = f"blocks.{i}."
            out[dst + "attn.qkv." + suffix] = torch.cat([
                state[src + f"attention.attention.{part}.{suffix}"]
                for part in ("query", "key", "value")
            ])
            out[dst + "attn.proj." + suffix] = state[src + "attention.output.dense." + suffix]
            for name in ("norm1", "norm2", "mlp.fc1", "mlp.fc2"):
                out[dst + name + "." + suffix] = state[src + name + "." + suffix]
    for i in range(12):
        for j in (1, 2):
            out[f"blocks.{i}.ls{j}.gamma"] = state[f"encoder.layer.{i}.layer_scale{j}.lambda1"]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    save_gguf(args.output, convert(load_file(args.checkpoint)), "dinov2-small", args.f16)


if __name__ == "__main__":
    main()
