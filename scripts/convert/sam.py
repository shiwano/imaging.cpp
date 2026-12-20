import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from gguf_writer import save_gguf


def convert(state):
    if state["vision_encoder.pos_embed"].shape != (1, 64, 64, 768):
        raise ValueError("Expected SAM ViT-B")
    out = {}
    for name, v in state.items():
        if name.startswith("vision_encoder."):
            name = name.removeprefix("vision_encoder.")
            if ".rel_pos_" in name:
                n = (len(v) + 1) // 2
                p = torch.arange(n)
                v = v[p[:, None] - p[None, :] + n - 1]
        elif name.startswith("prompt_encoder."):
            if ".mask_embed." in name:
                continue
            name = name.removeprefix("prompt_encoder.").removesuffix(".weight")
        elif name.startswith("mask_decoder."):
            name = name.removeprefix("mask_decoder.").removeprefix("transformer.")
            if name.startswith("iou_prediction_head.") or (name.startswith("output_hyper") and "_mlps.0." not in name):
                continue
            name = name.replace("output_hypernetworks_mlps.0", "hyper")
            if name.startswith("layers."):
                name = "decoder." + name.removeprefix("layers.")
            if name in ("iou_token.weight", "mask_tokens.weight"):
                name = name.removesuffix(".weight")
            if name.startswith("upscale_conv") and name.endswith(".weight"):
                v = v.permute(2, 3, 1, 0).flatten(0, 2)
        elif name == "shared_image_embedding.positional_embedding":
            name = "fourier"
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
    save_gguf(args.output, convert(load_file(args.checkpoint)), "sam-vit-base", args.f16)


if __name__ == "__main__":
    main()
