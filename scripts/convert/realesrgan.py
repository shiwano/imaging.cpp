import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf


def rrdbnet(state, parser: argparse.ArgumentParser):
    channels = state["conv_first.weight"].shape[1]
    variant = {
        (12, 702): ("realesrgan-x2plus", 23),
        (3, 702): ("realesrgan-x4plus", 23),
        (3, 192): ("realesrgan-x4plus-anime-6b", 6),
    }.get((channels, len(state)))
    if variant is None:
        parser.error("Expected RRDBNet x2plus, x4plus or x4plus_anime_6B")
    architecture, blocks = variant

    def conv(name, inputs=64, outputs=64):
        for suffix, shape in [
            ("weight", (outputs, inputs, 3, 3)),
            ("bias", (outputs,)),
        ]:
            key = f"{name}.{suffix}"
            if key not in state or state[key].shape != shape:
                parser.error(f"missing or incompatible tensor: {key}")

    conv("conv_first", channels)
    for i in range(blocks):
        for j in range(1, 4):
            for k in range(5):
                conv(f"body.{i}.rdb{j}.conv{k + 1}", 64 + 32 * k, 64 if k == 4 else 32)
    for name in ("conv_body", "conv_up1", "conv_up2", "conv_hr"):
        conv(name)
    conv("conv_last", outputs=3)
    return architecture


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
    if "conv_first.weight" in state and state["conv_first.weight"].ndim == 4:
        save_gguf(args.output, state, rrdbnet(state, parser), args.f16)
        return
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
