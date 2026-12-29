import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from numpy._core import multiarray


class HistoryBuffer:
    pass


def load_checkpoint(path, *, rtmpose=False):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        if rtmpose:
            if (
                digest
                != "c8b7641988ce785c987b8ad156e411f328b54766d353df19aea5b08433ef1aaf"
            ):
                raise ValueError("Expected OpenMMLab RTMPose-m WholeBody c8b76419")
        elif (
            digest != "0d9408b13cd863c4e95a149dd31232f88f2a12aa6cf8964ed74d7d97748c7a07"
        ):
            raise ValueError("Expected yzd-v/DWPose dw-ll_ucoco_384.pth")
        file.seek(0)
        with torch.serialization.safe_globals(
            [
                (HistoryBuffer, "mmengine.logging.history_buffer.HistoryBuffer"),
                (
                    multiarray._reconstruct,
                    "numpy.core.multiarray._reconstruct",
                ),
                (multiarray.scalar, "numpy.core.multiarray.scalar"),
                np.ndarray,
                np.dtype,
                np.dtypes.Float64DType,
                np.dtypes.Float32DType,
                np.dtypes.Int64DType,
                np.dtypes.UInt8DType,
            ]
        ):
            return torch.load(file, map_location="cpu", weights_only=True)["state_dict"]


def load_rtmw(path):
    from safetensors.torch import load_file

    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != "0dacbc65b9e1ab86a1152fff53cbba1d84a0734f179669b07ab18ec6898680e8":
        raise ValueError("Expected akore/rtmw-l-384x288 model.safetensors")
    return load_file(path)


def main():
    from gguf_writer import save_gguf

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--rtmw", action="store_true", help="Convert RTMW-L 384")
    variant.add_argument("--rtmpose", action="store_true", help="Convert RTMPose-m 256")
    args = parser.parse_args()
    if args.rtmw:
        state = load_rtmw(args.checkpoint)
        arch = "rtmw-l-384"
    else:
        state = load_checkpoint(args.checkpoint, rtmpose=args.rtmpose)
        arch = "rtmpose-m-256" if args.rtmpose else "dwpose-l-384"
    tensors = {}
    for name, value in state.items():
        if name.endswith(".conv.weight"):
            prefix = name.removesuffix(".conv.weight")
            bn = prefix + ".bn."
            scale = state[bn + "weight"] / (state[bn + "running_var"] + 1e-5).sqrt()
            tensors[prefix + ".weight"] = value * scale[:, None, None, None]
            tensors[prefix + ".bias"] = (
                state[bn + "bias"] - state[bn + "running_mean"] * scale
            )
        elif ".bn." not in name:
            tensors[name] = value
    save_gguf(args.output, tensors, arch, args.f16)


if __name__ == "__main__":
    main()
