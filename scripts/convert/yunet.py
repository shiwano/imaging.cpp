import argparse
import hashlib
from pathlib import Path

import onnx
import torch
from gguf_writer import save_gguf

SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    data = args.checkpoint.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        parser.error("expected face_detection_yunet_2023mar.onnx")
    graph = onnx.load_from_string(data).graph
    tensors = {t.name: t for t in graph.initializer}
    state = {}
    layers = {}
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        source, weight, bias = node.input
        if weight == "420":
            name = "stem"
        elif weight.isdigit():
            name = layers[source].removesuffix(".conv1") + ".conv2"
        else:
            name = weight.removesuffix(".weight")
        layers[node.output[0]] = name
        for key, suffix in [(weight, ".weight"), (bias, ".bias")]:
            state[name + suffix] = torch.from_numpy(
                onnx.numpy_helper.to_array(tensors[key]).copy()
            )
    save_gguf(args.output, state, "yunet", args.f16)


if __name__ == "__main__":
    main()
