import argparse
from pathlib import Path

import torch

if __package__:
    from . import gguf_writer
else:
    import gguf_writer


def architecture(state):
    return (
        "moge-3-vitl" if "refiner.input_proj.weight" in state else "moge-2-vitl-normal"
    )


def write_gguf(file, state):
    gguf_writer.write_gguf(file, state, architecture(state))


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = checkpoint["model_config"]
    if (
        config["encoder"]["backbone"] != "dinov2_vitl14"
        or config["encoder"]["intermediate_layers"] != [5, 11, 17, 23]
        or not config.get("normal_head")
    ):
        raise ValueError("Expected MoGe-2 ViT-L normal or MoGe-3 ViT-L")
    state = checkpoint["model"]
    if config.get("refiner") is None:
        if config.get("remap_output") != "exp" or any(
            k.startswith("refiner.") for k in state
        ):
            raise ValueError("Expected MoGe-2 ViT-L normal")
    else:
        refiner = config["refiner"]
        if (
            config.get("refiner_depth_resolution") != 256
            or refiner.get("model_channels") != [32, 64, 128, 256, 512]
            or refiner.get("downsample_factors") != [2, 2, 2, 2]
            or refiner.get("encoder_blocks_per_level") != 1
            or refiner.get("decoder_blocks_per_level") != 1
            or refiner.get("bottleneck_blocks") != 1
            or architecture(state) != "moge-3-vitl"
        ):
            raise ValueError("Expected MoGe-3 ViT-L refiner")
        for name, tensor in state.items():
            if name.startswith("refiner.") and tensor.ndim == 5:
                channels = tensor.shape[0]
                if tuple(tensor.shape) != (channels, 3, 3, 3, channels):
                    raise ValueError(f"Invalid sparse kernel: {name}")
                state[name] = tensor.flatten(1)
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    state = load_checkpoint(args.checkpoint)
    gguf_writer.save_gguf(args.output, state, architecture(state), args.f16)


if __name__ == "__main__":
    main()
