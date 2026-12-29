import argparse
import hashlib
from pathlib import Path

import torch
from gguf_writer import save_gguf

checkpoint_sha256 = "9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c"


def convert(state):
    result = {}
    for key, value in state.items():
        name = key.removeprefix("semantic_model.")
        if key.startswith("semantic_model."):
            if not key.endswith(".running_mean"):
                continue
            bn = key.removesuffix("running_mean")
            conv = bn.replace(".bn", ".conv").replace("downsample.1", "downsample.0")
            prefix = conv.removeprefix("semantic_model.")
            scale = state[bn + "weight"] / (state[bn + "running_var"] + 1e-5).sqrt()
            result[prefix + "weight"] = state[conv + "weight"] * scale[:, None, None, None]
            result[prefix + "bias"] = state[bn + "bias"] - value * scale
        elif name.startswith("attn_blks.") and ".self_attn." in name:
            continue
        elif ".in_proj_" in name:
            for part, chunk in zip("qkv", value.chunk(3)):
                result[name.replace(".in_proj_", f".{part}.")] = chunk
        elif ".splitconv." in name:
            for part, chunk in zip(("feature", "gate"), value.chunk(2)):
                result[name.replace("splitconv", part)] = chunk
        else:
            result[name] = value
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    with args.checkpoint.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != checkpoint_sha256:
            raise ValueError("expected cfanet_nr_koniq_res50-9a73138b.pth")
        source.seek(0)
        state = torch.load(source, map_location="cpu", weights_only=True)
    save_gguf(args.output, convert(state["params"]), "topiq-nr", args.f16)
