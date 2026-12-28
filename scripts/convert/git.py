"""Convert Microsoft GIT-base captioning checkpoints to GGUF."""

import argparse
from pathlib import Path

import torch

from gguf_writer import save_gguf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=("coco", "vatex"), required=True)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    vocab = (args.checkpoint / "vocab.txt").read_text(encoding="utf-8").splitlines()
    if len(vocab) != 30522 or vocab[101:103] != ["[CLS]", "[SEP]"]:
        parser.error("expected GIT-base WordPiece vocabulary")
    state = torch.load(
        args.checkpoint / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {}
    for key, value in state.items():
        if key.endswith(".position_ids"):
            continue
        name = (
            key.removeprefix("git.")
            .replace("image_encoder.vision_model.", "vision.")
            .replace("visual_projection.visual_projection.", "projection.")
            .replace("img_temperal_embedding.", "img_temporal_embedding.")
        )
        if name == "vision.embeddings.patch_embedding.weight":
            value = value.flatten(1)
        if name == "vision.embeddings.position_embedding.weight":
            name = "vision.position"
        weights[name] = value
    frames = sum(k.startswith("img_temporal_embedding.") for k in weights)
    if frames != (6 if args.variant == "vatex" else 0):
        parser.error("checkpoint does not match variant")
    save_gguf(
        args.output, weights, f"git-base-{args.variant}", args.f16, {"git.vocab": vocab}
    )


if __name__ == "__main__":
    main()
