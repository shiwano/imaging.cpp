import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf


def convert(state, width, sidd):
    tensors = {}

    def take(name, *shape):
        if name not in state or tuple(state[name].shape) != shape:
            raise ValueError(f"missing or incompatible tensor: {name}")
        tensors[name] = state[name]

    def conv(name, inputs, outputs, kernel=1, bias=True):
        take(name + ".weight", outputs, inputs, kernel, kernel)
        if kernel == 1:
            tensors[name + ".weight"] = state[name + ".weight"].reshape(outputs, inputs)
        if bias:
            take(name + ".bias", outputs)

    def blocks(prefix, count, channels):
        for i in range(count):
            name = f"{prefix}.{i}."
            for key in ("beta", "gamma"):
                take(name + key, 1, channels, 1, 1)
                tensors[name + key] = state[name + key].flatten()
            for norm in ("norm1", "norm2"):
                take(name + norm + ".weight", channels)
                take(name + norm + ".bias", channels)
            conv(name + "conv1", channels, 2 * channels)
            conv(name + "conv2", 1, 2 * channels, 3)
            conv(name + "sca.1", channels, channels)
            conv(name + "conv3", channels, channels)
            conv(name + "conv4", channels, 2 * channels)
            conv(name + "conv5", channels, channels)

    conv("intro", 3, width, 3)
    conv("ending", width, 3, 3)
    for i, count in enumerate((2, 2, 4, 8) if sidd else (1, 1, 1, 28)):
        channels = width << i
        blocks(f"encoders.{i}", count, channels)
        conv(f"downs.{i}", channels, 2 * channels, 2)
        conv(f"ups.{3-i}.0", 2 * channels, 4 * channels, bias=False)
        blocks(f"decoders.{3-i}", 2 if sidd else 1, channels)
    blocks("middle_blks", 12 if sidd else 1, width * 16)
    if len(tensors) != len(state):
        raise ValueError("unexpected NAFNet tensors")
    return tensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")["params"]
    width = state["intro.weight"].shape[0]
    if width not in (32, 64):
        parser.error("expected NAFNet width32 or width64")
    sidd = "middle_blks.1.beta" in state
    architecture = f"nafnet-{'sidd' if sidd else 'gopro'}-width{width}"
    save_gguf(args.output, convert(state, width, sidd), architecture, args.f16)


if __name__ == "__main__":
    main()
