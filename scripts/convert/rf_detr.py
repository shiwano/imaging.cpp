import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf
from safetensors.torch import load_file


def convert(state):
    base = "backbone.0.encoder.encoder."
    embed = base + "embeddings."
    if state[embed + "position_embeddings"].shape != (1, 577, 384):
        raise ValueError("expected RF-DETR Nano")
    tensors = {
        "cls": state[embed + "cls_token"].flatten(),
        "position": state[embed + "position_embeddings"][0],
        "query": state["query_feat.weight"][:300],
        "reference": state["refpoint_embed.weight"][:300],
    }

    def copy(dst, src):
        for suffix in (".weight", ".bias"):
            tensors[dst + suffix] = state[src + suffix]

    copy("patch", embed + "patch_embeddings.projection")
    copy("backbone_norm", base + "layernorm")
    for i in range(12):
        src = base + f"encoder.layer.{i}."
        dst = f"blocks.{i}."
        for key in ("norm1", "norm2", "mlp.fc1", "mlp.fc2"):
            copy(dst + key, src + key)
        for j in (1, 2):
            tensors[dst + f"ls{j}.gamma"] = state[src + f"layer_scale{j}.lambda1"]
        copy(dst + "attn.proj", src + "attention.output.dense")
        for suffix in (".weight", ".bias"):
            tensors[dst + "attn.qkv" + suffix] = torch.cat(
                [state[src + "attention.attention." + k + suffix] for k in ("query", "key", "value")]
            )

    for key, value in state.items():
        if key.startswith("backbone.0.projector.stages.0."):
            tensors[key.removeprefix("backbone.0.projector.stages.0.")] = value
        elif key.startswith("transformer.decoder."):
            name = key.removeprefix("transformer.decoder.")
            if ".in_proj_" in name:
                prefix, suffix = name.split("in_proj_")
                for part, chunk in zip("qkv", value.chunk(3)):
                    tensors[prefix + part + "." + suffix] = chunk
            else:
                tensors[name] = value
        elif key.startswith(("bbox_embed.", "class_embed.")):
            tensors[key] = value
    for name in ("enc_output", "enc_output_norm", "enc_out_class_embed"):
        copy(name, "transformer." + name + ".0")
    for i in range(3):
        copy(f"enc_box.{i}", f"transformer.enc_out_bbox_embed.0.layers.{i}")
    return tensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    save_gguf(args.output, convert(load_file(args.checkpoint)), "rf-detr-nano", args.f16)


if __name__ == "__main__":
    main()
