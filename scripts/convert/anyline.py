import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf


def convert(state):
    tensors = {}

    def conv(name, inputs, outputs, kernel=3, transpose=False):
        weight, bias = state[name + ".weight"], state[name + ".bias"]
        if weight.shape != (outputs, inputs, kernel, kernel) or bias.shape != (outputs,):
            raise ValueError(f"incompatible layer: {name}")
        if transpose:
            # Split stride-2 transposed convolution into four PixelShuffle phases.
            pad = kernel // 2 - 1
            weight = torch.nn.functional.pad(weight, (pad,) * 4).transpose(0, 1)
            k = kernel - 1
            weight = weight.reshape(outputs, inputs, k, 2, k, 2).flip(2, 4)
            weight = weight.permute(0, 3, 5, 1, 2, 4).reshape(outputs * 4, inputs, k, k)
            bias = bias.repeat_interleave(4)
        tensors[name + ".weight"] = weight
        tensors[name + ".bias"] = bias

    conv("block_1.conv1", 3, 16)
    conv("block_1.conv2", 16, 16)
    conv("block_2.conv1", 16, 32)
    conv("block_2.conv2", 32, 32)
    conv("side_1.conv", 16, 32, 1)
    conv("pre_dense_3.conv", 32, 48, 1)
    conv("dblock_3.denselayer1.conv1", 32, 48)
    conv("dblock_3.denselayer1.conv2", 48, 48)
    for i, channels in enumerate((16, 32, 48), 1):
        prefix = f"up_block_{i}.features."
        out = 16 if i == 3 else 1
        conv(prefix + "0", channels, out, 1)
        conv(prefix + "2", out, out, 4 if i == 3 else 2, transpose=True)
    conv("up_block_3.features.3", 16, 1, 1)
    conv("up_block_3.features.5", 1, 1, 4, transpose=True)
    conv("block_cat.DWconv1", 1, 24)
    conv("block_cat.DWconv2", 1, 24)
    if state.keys() != tensors.keys():
        raise ValueError("unexpected MTEED tensors")
    return tensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    save_gguf(args.output, convert(state), "anyline", args.f16)


if __name__ == "__main__":
    main()
