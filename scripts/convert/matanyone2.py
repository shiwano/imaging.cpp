import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf
from safetensors.torch import load_file


def convert(state):
    tensors = {}
    for name in list(state):
        if not name.endswith(".running_mean"):
            continue
        prefix, bn = name.removesuffix(".running_mean").rsplit(".", 1)
        layer = "conv" + bn[-1] if bn.startswith("bn") else "0"
        if prefix == "temp_sparity":
            layer = "conv1x1_v2" if bn == "bn1" else "conv3x3"
        conv = prefix + "." + layer
        norm = prefix + "." + bn + "."
        scale = state.pop(norm + "weight") / torch.sqrt(
            state.pop(norm + "running_var") + 1e-5
        )
        state[conv + ".bias"] = state.pop(norm + "bias") - scale * state.pop(name)
        state[conv + ".weight"] *= scale[:, None, None, None]
    for name, value in state.items():
        if name.startswith(
            ("aux_computer.", "mask_decoder.pred_seg", "object_transformer.mask_pred.3")
        ) or name.endswith(("num_batches_tracked", "inv_freq")):
            continue
        name = name.replace("object_transformer.", "ot.")
        if ".in_proj_" in name:
            prefix, kind = name.split(".in_proj_")
            for part, chunk in zip("qkv", value.chunk(3)):
                tensors[f"{prefix}.{part}.{kind}"] = chunk
        elif value.ndim == 3:
            tensors[name] = value.unsqueeze(2)
        elif name in ("ot.query_init.weight", "ot.query_emb.weight"):
            tensors[name.removesuffix(".weight")] = value
        else:
            tensors[name] = value
    return tensors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    save_gguf(args.output, convert(load_file(args.checkpoint)), "matanyone2", args.f16)
