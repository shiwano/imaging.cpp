import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf


def convert(state):
    if state["encoder.arch.norm0.weight"].shape != (96,) or state[
        "decoder.color_decoder.query_feat.weight"
    ].shape != (100, 256):
        raise ValueError("expected ddcolor_paper_tiny")
    result = {}
    for key, value in state.items():
        name = key.removeprefix("encoder.arch.").removeprefix("decoder.color_decoder.")
        if name in ("mean", "std"):
            result[name] = value.flatten()
            continue
        if name.startswith("norm.") or name.endswith(
            (".num_batches_tracked", ".weight_u", ".weight_v")
        ):
            continue
        if name.endswith("running_mean"):
            prefix = key.removesuffix("running_mean")
            scale = state[prefix + "weight"] / (state[prefix + "running_var"] + 1e-5).sqrt()
            result[prefix + "scale"] = scale
            result[prefix + "offset"] = state[prefix + "bias"] - value * scale
            continue
        if key.rsplit(".", 1)[0] + ".running_mean" in state:
            continue
        if name.endswith("weight_orig"):
            prefix = key.removesuffix("orig")
            sigma = state[prefix + "u"].dot(value.flatten(1).mv(state[prefix + "v"]))
            value = value / sigma
            name = name.removesuffix("_orig")
        name = (
            name.replace("transformer_cross_attention_layers", "cross")
            .replace("transformer_self_attention_layers", "self")
            .replace("transformer_ffn_layers", "ffn")
            .replace(".multihead_attn.", ".")
            .replace(".self_attn.", ".")
        )
        if ".in_proj_" in name:
            for part, chunk in zip("qkv", value.chunk(3)):
                result[name.replace(".in_proj_", f".{part}.")] = chunk
        elif name == "level_embed.weight":
            for i, level in enumerate(value):
                result[f"level.{i}"] = level
        elif name in ("query_feat.weight", "query_embed.weight"):
            result[name.removesuffix(".weight")] = value
        elif name == "refine_net.0.0.weight":
            result["refine.color"] = value[:, :100, 0, 0]
            result["refine.rgb"] = value[:, 100:, 0, 0]
        else:
            result[name] = value
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    save_gguf(args.output, convert(state), "ddcolor-tiny", args.f16)
