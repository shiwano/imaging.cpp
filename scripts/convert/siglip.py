import argparse
from pathlib import Path

from safetensors.torch import load_file

from gguf_writer import save_gguf


def convert(state):
    if state["vision_model.embeddings.position_embedding.weight"].shape != (196, 768):
        raise ValueError("Expected SigLIP Base patch16 224")
    out = {}
    for name, value in state.items():
        if not name.startswith("vision_model."):
            continue
        name = name.removeprefix("vision_model.").removeprefix("encoder.")
        if name == "embeddings.position_embedding.weight":
            name = "position"
        if name.startswith("head.attention.in_proj_"):
            for key, part in zip("qkv", value.chunk(3)):
                out[f"head.attention.{key}_proj.{name.split('_')[-1]}"] = part
        else:
            out[name] = value
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    save_gguf(args.output, convert(load_file(args.checkpoint)), "siglip-base-patch16-224", args.f16)


if __name__ == "__main__":
    main()
