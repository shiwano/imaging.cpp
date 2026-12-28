import argparse
from pathlib import Path

from gguf_writer import save_gguf
from safetensors.torch import load_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    state = {
        name.removeprefix("model.backbone.").removeprefix("model."): tensor
        for name, tensor in load_file(args.checkpoint).items()
        if name.startswith(("model.backbone.", "model.head.", "model.cam_dec."))
        and "_aux" not in name
        and (
            args.video
            or not name.startswith(("model.cam_dec.fc_t.", "model.cam_dec.fc_qvec."))
        )
    }
    sizes: dict[tuple[int, ...], str] = {
        (1, 1370, 384): "small",
        (1, 1370, 768): "base",
    }
    size = sizes.get(tuple(state["pretrained.pos_embed"].shape))
    if not size or "pretrained.camera_token" not in state:
        parser.error("Expected DA3-SMALL or DA3-BASE")
    if args.video:
        if size != "small":
            parser.error("--video requires DA3-SMALL")
        size += "-video"
    save_gguf(args.output, state, f"depth-anything-3-{size}", args.f16)


if __name__ == "__main__":
    main()
