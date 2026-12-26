import argparse
from pathlib import Path

import torch

if __package__:
    from .gguf_writer import save_gguf
else:
    from gguf_writer import save_gguf


def convert(directory):
    state = {}
    for model in ("lafc", "fgt"):
        path = directory / f"{model}.pth.tar"
        weights = torch.load(path, map_location="cpu", weights_only=True)[
            "model_state_dict"
        ]
        for key, value in weights.items():
            if key.startswith("net.edgeDetector."):
                continue
            name = key.removeprefix("net.").replace(".featureConv", "")
            name = name.replace("first_t_transformer", "t0").replace(
                "first_s_transformer", "s0"
            )
            for i in range(3):
                for axis in "ts":
                    name = name.replace(
                        f"transformer.{i}.{axis}_transformer", f"{axis}{i + 1}"
                    )
            if value.ndim == 5:
                if value.shape[2] == 1:
                    value = value.squeeze(2)
                else:
                    value = value.transpose(1, 2).flatten(1, 2)
            state[f"{model}.{name}"] = value
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    save_gguf(args.output, convert(args.directory), "fgt-lafc", args.f16)
