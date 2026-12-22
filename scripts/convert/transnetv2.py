import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf


def convert(state):
    result = {}
    for stage in range(3):
        for block in range(2):
            prefix = f"SDDCNN.{stage}.DDCNN.{block}."
            name = f"stage.{stage}.{block}"
            for dilation in (1, 2, 4, 8):
                conv = prefix + f"Conv3D_{dilation}.layers."
                spatial = state[conv + "0.weight"]
                temporal = state[conv + "1.weight"]
                result[f"{name}.{dilation}.spatial.weight"] = spatial.squeeze(2)
                result[f"{name}.{dilation}.temporal.weight"] = temporal.squeeze(-1)
            bn = prefix + "bn."
            scale = state[bn + "weight"] / torch.sqrt(state[bn + "running_var"] + 1e-3)
            result[name + ".scale"] = scale
            result[name + ".bias"] = state[bn + "bias"] - scale * state[bn + "running_mean"]
    for name in ("frame_sim_layer.projection", "frame_sim_layer.fc",
                 "color_hist_layer.fc", "fc1", "cls_layer1"):
        for suffix in (".weight", ".bias"):
            result[name + suffix] = state[name + suffix]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    save_gguf(args.output, convert(state), "transnetv2", args.f16)


if __name__ == "__main__":
    main()
