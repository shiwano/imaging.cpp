import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    if args.checkpoint.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(args.checkpoint)
    else:
        state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if state["pretrained.pos_embed"].shape != (1, 1370, 384) or state[
        "depth_head.projects.0.weight"
    ].shape != (48, 384, 1, 1):
        parser.error("Expected Depth Anything V2 Small")
    state["image_mean"] = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    state["image_std"] = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    save_gguf(args.output, state, "depth-anything-v2-vits", args.f16)


if __name__ == "__main__":
    main()
