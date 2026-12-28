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
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if len(state) != 188 or state["time_emb"].shape != (1, 60, 1110):
        raise ValueError("expected CoTracker3 scaled_offline.pth")
    tensors = {k.removeprefix("updateformer."): v for k, v in state.items()}
    save_gguf(args.output, tensors, "cotracker3-offline", args.f16)


if __name__ == "__main__":
    main()
