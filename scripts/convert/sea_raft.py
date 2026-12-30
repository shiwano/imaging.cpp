import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf
from safetensors.torch import load_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    state = load_file(args.checkpoint)
    variant = "m" if "cnet.layer3.5.conv2.weight" in state else "s"
    for encoder in ("cnet", "fnet"):
        for stage, count in enumerate((3, 4, 6) if variant == "m" else (2, 2, 2), 1):
            blocks = {k.split(".")[2] for k in state if k.startswith(f"{encoder}.layer{stage}.")}
            if blocks != set(map(str, range(count))):
                raise ValueError(f"Unexpected {encoder} layer{stage} depth")

    for key in list(state):
        if not key.endswith(".running_mean"):
            continue
        prefix, bn, _ = key.rsplit(".", 2)
        conv = prefix + "." + ("downsample.0" if bn == "bn3" else "conv" + bn[-1])
        norm = prefix + "." + bn + "."
        scale = state.pop(norm + "weight") * torch.rsqrt(state.pop(norm + "running_var") + 1e-5)
        state[conv + ".weight"] = state[conv + ".weight"] * scale[:, None, None, None]
        state[conv + ".bias"] = (state[conv + ".bias"] - state.pop(key)) * scale + state.pop(norm + "bias")
        state.pop(norm + "num_batches_tracked")
    save_gguf(args.output, state, "sea-raft-" + variant, args.f16)


if __name__ == "__main__":
    main()
