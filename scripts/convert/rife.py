import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf


def convert(state):
    result = {}
    for key, value in state.items():
        name = key.removeprefix("module.")
        if not name.startswith(("encode.", "block")):
            continue
        if name.endswith(".beta"):
            value = value.flatten()
        if ".lastconv." in name or name.startswith("encode.cnn3."):
            if name.endswith(".bias"):
                value = value.repeat_interleave(4)
            else:
                # Split stride-2 transpose convolution into four PixelShuffle phases.
                cin, cout, _, _ = value.shape
                kernels = value.new_zeros(cout, 2, 2, cin, 3, 3)
                for y in range(4):
                    for x in range(4):
                        kernels[:, (y + 1) % 2, (x + 1) % 2, :, 2 - (y + 1) // 2, 2 - (x + 1) // 2] = value[:, :, y, x].T
                value = kernels.flatten(0, 2)
        result[name] = value
    if "block4.lastconv.0.weight" not in result:
        raise ValueError("expected RIFE 4.26 flownet.pkl")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    save_gguf(args.output, convert(state), "rife-4.26", args.f16)


if __name__ == "__main__":
    main()
