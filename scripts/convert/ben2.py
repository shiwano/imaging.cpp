import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf
from safetensors.torch import load_file


def convert(state):
    if (
        state["backbone.patch_embed.proj.weight"].shape != (128, 3, 4, 4)
        or "dec_blk4.sal_conv.weight" not in state
    ):
        raise ValueError("Expected BEN2 Base")
    output = {}
    for key, tensor in state.items():
        if key.startswith("sideout") or key.endswith("relative_position_index"):
            continue
        if key.endswith("relative_position_bias_table"):
            prefix = key.removesuffix("relative_position_bias_table")
            index = state[prefix + "relative_position_index"]
            if index.shape != (144, 144):
                raise ValueError("Expected Swin window size 12")
            output[prefix + "bias"] = tensor[index.long()].permute(2, 0, 1).contiguous()
        elif ".in_proj_" in key:
            prefix, field = key.split(".in_proj_")
            for name, part in zip("qkv", tensor.chunk(3)):
                output[f"{prefix}.{name}.{field}"] = part
        else:
            output[key] = tensor
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    save_gguf(args.output, convert(load_file(args.checkpoint)), "ben2-base", args.f16)


if __name__ == "__main__":
    main()
