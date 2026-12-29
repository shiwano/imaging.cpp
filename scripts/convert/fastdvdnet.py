import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf


def convert(state):
    state = {k.removeprefix("module."): v for k, v in state.items()}
    tensors = {}

    def take(name, shape):
        value = state.pop(name)
        if tuple(value.shape) != shape:
            raise ValueError(f"invalid shape for {name}")
        return value

    def conv(path, inputs, outputs, bn=True, groups=1):
        name = stage + path
        weight = take(name + ".weight", (outputs, inputs, 3, 3))
        if bn:
            prefix, index = name.rsplit(".", 1)
            norm = f"{prefix}.{int(index) + 1}."
            state.pop(norm + "num_batches_tracked", None)
            scale = take(norm + "weight", (outputs,)) / torch.sqrt(
                take(norm + "running_var", (outputs,)) + 1e-5
            )
            bias = take(norm + "bias", (outputs,)) - scale * take(
                norm + "running_mean", (outputs,)
            )
            weight = weight * scale[:, None, None, None]
            for i, chunk in enumerate(bias.chunk(groups)):
                key = f"{name}.{i}" if groups > 1 else name
                tensors[key + ".bias"] = chunk
        for i, chunk in enumerate(weight.chunk(groups)):
            key = f"{name}.{i}" if groups > 1 else name
            tensors[key + ".weight"] = chunk

    for stage in ("temp1.", "temp2."):
        conv("inc.convblock.0", 4, 90, groups=3)
        conv("inc.convblock.3", 90, 32)
        for i, dim in enumerate((64, 128)):
            down = f"downc{i}.convblock."
            up = f"upc{i + 1}.convblock."
            conv(down + "0", dim // 2, dim)
            for layer in ("0", "3"):
                conv(down + "3.convblock." + layer, dim, dim)
                conv(up + "0.convblock." + layer, dim, dim)
            conv(up + "1", dim, 2 * dim, bn=False)
        conv("outc.convblock.0", 32, 32)
        conv("outc.convblock.3", 32, 3, bn=False)
    if state:
        raise ValueError("unexpected FastDVDnet tensors")
    return tensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    save_gguf(args.output, convert(state), "fastdvdnet", args.f16)


if __name__ == "__main__":
    main()
