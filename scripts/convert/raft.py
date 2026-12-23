import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf
from torchvision.models.optical_flow import raft_small


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = raft_small(weights=None)
    model.load_state_dict(state)
    save_gguf(args.output, model.state_dict(), "raft-small", args.f16)


if __name__ == "__main__":
    main()
