import argparse
import hashlib
from pathlib import Path

import torch
from gguf_writer import save_gguf

architectures = {
    "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609": "video-depth-anything-small",
    "3c28432b4e1f0d7bb31cad5151b6313b49457db5aa58d82e85bfb0f8b1311b33": "metric-video-depth-anything-small",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    with args.checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest not in architectures:
            raise ValueError(
                "Expected an official Video Depth Anything Small checkpoint"
            )
        file.seek(0)
        state = torch.load(file, map_location="cpu", weights_only=True)
    out = {}
    for key, value in state.items():
        if key == "pretrained.mask_token":
            continue
        key = key.replace("head.motion_modules.", "motion.").replace(
            ".temporal_transformer.", "."
        )
        key = key.replace(".transformer_blocks.0.", ".").replace(
            ".attention_blocks.", ".attn."
        )
        out[key] = value
    save_gguf(args.output, out, architectures[digest], args.f16)


if __name__ == "__main__":
    main()
