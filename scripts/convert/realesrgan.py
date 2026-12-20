import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
    layers = {101: 34, 53: 18}.get(len(state))
    if not layers:
        parser.error("Expected SRVGGNetCompact x4 with 16 or 32 body convolutions")
    for i in range(layers):
        channels = 48 if i == layers - 1 else 64
        shapes = {
            f"body.{2 * i}.weight": (channels, 64 if i else 3, 3, 3),
            f"body.{2 * i}.bias": (channels,),
        }
        if channels == 64:
            shapes[f"body.{2 * i + 1}.weight"] = (64,)
        for name, shape in shapes.items():
            if name not in state or tuple(state[name].shape) != shape:
                parser.error(f"missing or incompatible tensor: {name}")
    architecture = "realesr-general-x4v3" if layers == 34 else "realesr-animevideov3"
    save_gguf(args.output, state, architecture, args.f16)


if __name__ == "__main__":
    main()
