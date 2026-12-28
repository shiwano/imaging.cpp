import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from gguf_writer import save_gguf


class HistoryBuffer:
    pass


def load_checkpoint(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != "0d9408b13cd863c4e95a149dd31232f88f2a12aa6cf8964ed74d7d97748c7a07":
            raise ValueError("Expected yzd-v/DWPose dw-ll_ucoco_384.pth")
        file.seek(0)
        with torch.serialization.safe_globals([
            (HistoryBuffer, "mmengine.logging.history_buffer.HistoryBuffer"),
            (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
            (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.ndarray, np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType,
            np.dtypes.Int64DType, np.dtypes.UInt8DType,
        ]):
            return torch.load(file, map_location="cpu", weights_only=True)["state_dict"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    state = load_checkpoint(args.checkpoint)
    tensors = {}
    for name, value in state.items():
        if name.endswith(".conv.weight"):
            prefix = name.removesuffix(".conv.weight")
            bn = prefix + ".bn."
            scale = state[bn + "weight"] / (state[bn + "running_var"] + 1e-5).sqrt()
            tensors[prefix + ".weight"] = value * scale[:, None, None, None]
            tensors[prefix + ".bias"] = state[bn + "bias"] - state[bn + "running_mean"] * scale
        elif ".bn." not in name:
            tensors[name] = value
    save_gguf(args.output, tensors, "dwpose-l-384", args.f16)


if __name__ == "__main__":
    main()
