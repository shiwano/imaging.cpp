import argparse
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import tflite
import torch

from gguf_writer import save_gguf

SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def convert(data, prefix, state):
    model = tflite.Model.GetRootAs(data)
    graph = model.Subgraphs(0)
    ops = tflite.BuiltinOperator
    constants = {}

    def read(i):
        tensor = graph.Tensors(i)
        raw = model.Buffers(tensor.Buffer()).DataAsNumpy()
        dtype = "<f2" if tensor.Type() == tflite.TensorType.FLOAT16 else "<f4"
        return torch.from_numpy(
            raw.view(dtype)
            .astype("f4")
            .reshape(tuple(tensor.ShapeAsNumpy()) if tensor.ShapeLength() else ())
        )

    conv = norm = 0
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        kind = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        if kind == ops.DEQUANTIZE:
            constants[op.Outputs(0)] = read(op.Inputs(0))
        elif kind in (ops.CONV_2D, ops.DEPTHWISE_CONV_2D):
            if prefix == "mesh" and op.Outputs(0) == 471:
                continue
            name = f"{prefix}.conv{conv}"
            conv += 1
            weight = constants[op.Inputs(1)]
            if kind == ops.DEPTHWISE_CONV_2D:
                weight = weight.permute(3, 0, 1, 2)
            else:
                weight = weight.permute(0, 3, 1, 2)
            state[name + ".weight"] = weight
            state[name + ".bias"] = constants[op.Inputs(2)]
        elif kind == ops.PRELU:
            state[f"{prefix}.prelu{norm}"] = constants[op.Inputs(1)].flatten()
            norm += 1
        elif prefix == "blend" and kind == ops.CONCATENATION:
            state["blend.token"] = constants[op.Inputs(0)].flatten()
        elif prefix == "blend" and kind == ops.MUL and op.Inputs(1) in constants:
            scale = constants[op.Inputs(1)]
            if scale.numel() == 64:
                state[f"blend.norm{norm}"] = scale
                norm += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(args.input.read_bytes()).hexdigest() != SHA256:
        parser.error("expected MediaPipe Face Landmarker float16 bundle v1")
    state = {}
    with zipfile.ZipFile(args.input) as bundle:
        convert(bundle.read("face_detector.tflite"), "detector", state)
        convert(bundle.read("face_landmarks_detector.tflite"), "mesh", state)
        convert(bundle.read("face_blendshapes.tflite"), "blend", state)
    save_gguf(args.output, state, "mediapipe-face-landmarker", args.f16)


if __name__ == "__main__":
    main()
