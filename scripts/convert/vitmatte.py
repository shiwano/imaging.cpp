import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn.functional import interpolate

from gguf_writer import save_gguf


def convert(state):
    if state["backbone.embeddings.projection.weight"].shape != (384, 4, 16, 16):
        raise ValueError("expected ViTMatte-S")
    out = {}
    for key, value in state.items():
        if not key.startswith("backbone."):
            continue
        name = key.removeprefix("backbone.").removeprefix("encoder.")
        if name == "embeddings.position_embeddings":
            pos = value[:, 1:].transpose(1, 2).reshape(1, 384, 14, 14)
            for n in (32, 64):
                grid = interpolate(pos, (n, n), mode="bicubic", align_corners=False)
                out[f"pos.{n}"] = grid.reshape(384, -1).T
        elif ".rel_pos_" in name:
            for n in ((14,) if len(value) == 27 else (32, 64)):
                table = interpolate(value.T[None], 2 * n - 1, mode="linear", align_corners=False)[0].T
                p = torch.arange(n)
                out[f"{name}.{n}"] = table[p[:, None] - p[None, :] + n - 1]
        elif value.ndim == 4 and value.shape[2:] == (1, 1):
            out[name] = value.flatten(1)
        else:
            out[name] = value

    def fold(name, conv, bn):
        scale = state[bn + ".weight"] / torch.sqrt(state[bn + ".running_var"] + 1e-5)
        out[name + ".weight"] = state[conv + ".weight"] * scale[:, None, None, None]
        bias = state.get(conv + ".bias", 0) - state[bn + ".running_mean"]
        out[name + ".bias"] = bias * scale + state[bn + ".bias"]

    for i in range(3):
        p = f"decoder.convstream.convs.{i}"
        fold(f"stream.{i}", p + ".conv", p + ".batch_norm")
    for i in range(4):
        p = f"decoder.fusion_blocks.{i}.conv"
        fold(f"fusion.{i}", p + ".conv", p + ".batch_norm")
    p = "decoder.matting_head.matting_convs."
    fold("head", p + "0", p + "1")
    out["alpha.weight"] = state[p + "3.weight"].flatten(1)
    out["alpha.bias"] = state[p + "3.bias"]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    save_gguf(args.output, convert(load_file(args.checkpoint)), "vitmatte-small-composition-1k", args.f16)


if __name__ == "__main__":
    main()
