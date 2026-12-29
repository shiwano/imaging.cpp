import argparse
import hashlib
from pathlib import Path

import torch
from gguf_writer import save_gguf

checkpoints = {
    10: "0005b707e0e6f75b4d13c7447e2f184858ddbdcec95aa7eb8c07e8afa1d26bd9",
    20: "1b47fa32f358630e3de3430c91296535a0011b16f0518dacd5b847f123023d45",
    30: "3b906265f869a90793e91f4532f7b3aa4de8146195acd156464bbe9b473a482d",
    40: "265c18d8809aaca0cd97a6283bee0ed1883ab88395e456381264cac2bb7b5867",
}


def convert(state):
    tensors = {}
    for key, value in state.items():
        if key.endswith((".attn_mask", ".relative_position_index")):
            continue
        if key.endswith(".relative_position_bias_table"):
            prefix = key.removesuffix("relative_position_bias_table")
            index = state[prefix + "relative_position_index"]
            tensors[prefix + "bias"] = value[index.long()].permute(2, 0, 1).contiguous()
        else:
            tensors[key] = value
    return tensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quality", type=int, choices=checkpoints, required=True)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    with args.checkpoint.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != checkpoints[args.quality]:
            parser.error("expected the matching SwinIR v0.0 colorCAR checkpoint")
        file.seek(0)
        state = torch.load(file, map_location="cpu", weights_only=True)["params"]
    save_gguf(args.output, convert(state), f"swinir-jpeg{args.quality}", args.f16)


if __name__ == "__main__":
    main()
