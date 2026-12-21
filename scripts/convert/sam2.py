import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from gguf_writer import save_gguf


def convert(state):
    trunk = "image_encoder.trunk."
    if (
        "no_obj_embed_spatial" not in state
        or state[trunk + "pos_embed"].shape != (1, 96, 7, 7)
        or trunk + "blocks.11.norm1.weight" not in state
        or trunk + "blocks.12.norm1.weight" in state
    ):
        raise ValueError("Expected SAM 2.1 Hiera Tiny")
    pos = F.interpolate(state[trunk + "pos_embed"], size=(256, 256), mode="bicubic")
    pos += state[trunk + "pos_embed_window"].repeat(1, 1, 32, 32)
    out = {"pos_embed": pos.flatten(2).transpose(1, 2), "no_mem_embed": state["no_mem_embed"]}
    for key, v in state.items():
        if key.startswith((trunk + "blocks.", trunk + "patch_embed.")):
            name = key.removeprefix(trunk)
        elif key.startswith("image_encoder.neck.convs."):
            name = key.removeprefix("image_encoder.neck.convs.").replace(".conv.", ".")
            name = "neck." + name
            if v.ndim == 4:
                v = v.flatten(1)
        elif key.startswith("sam_prompt_encoder."):
            name = key.removeprefix("sam_prompt_encoder.").removesuffix(".weight")
            if name.startswith("mask_downscaling."):
                continue
            name = name.replace("point_embeddings.", "point_embed.")
            if name == "pe_layer.positional_encoding_gaussian_matrix":
                name = "fourier"
        elif key.startswith("sam_mask_decoder."):
            name = key.removeprefix("sam_mask_decoder.")
            if name.startswith("transformer."):
                name = name.removeprefix("transformer.")
                if name.startswith("layers."):
                    name = "decoder." + name.removeprefix("layers.")
                name = name.replace(".norm", ".layer_norm").replace("norm_final_attn", "layer_norm_final_attn")
                name = name.replace("mlp.layers.0", "mlp.lin1").replace("mlp.layers.1", "mlp.lin2")
            elif name.startswith("output_upscaling."):
                _, index, suffix = name.split(".")
                layer = {"0": "upscale_conv1", "1": "upscale_layer_norm", "3": "upscale_conv2"}[index]
                name = f"{layer}.{suffix}"
                if v.ndim == 4:
                    v = v.permute(2, 3, 1, 0).flatten(0, 2)
            elif name.startswith("output_hypernetworks_mlps.0."):
                index, suffix = name.split(".")[-2:]
                layer = ["proj_in", "layers.0", "proj_out"][int(index)]
                name = f"hyper.{layer}.{suffix}"
            elif name.startswith("conv_s"):
                if v.ndim == 4:
                    v = v.flatten(1)
            elif name in ("obj_score_token.weight", "iou_token.weight", "mask_tokens.weight"):
                name = name.removesuffix(".weight")
            else:
                continue
        else:
            continue
        out[name] = v
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    save_gguf(args.output, convert(state), "sam2.1-hiera-tiny", args.f16)


if __name__ == "__main__":
    main()
