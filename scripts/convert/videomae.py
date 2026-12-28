import argparse
import json
from pathlib import Path

import numpy as np
import torch
from gguf_writer import save_gguf
from safetensors.torch import load_file


def convert(directory):
    config = json.loads((directory / "config.json").read_text())
    expected = {
        "model_type": "videomae",
        "hidden_size": 768,
        "hidden_act": "gelu",
        "image_size": 224,
        "patch_size": 16,
        "tubelet_size": 2,
        "num_frames": 16,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "use_mean_pooling": True,
        "layer_norm_eps": 1e-12,
    }
    if any(config.get(k) != v for k, v in expected.items()) or len(config["id2label"]) != 400:
        raise ValueError("expected VideoMAE Base fine-tuned on Kinetics-400")
    labels = [config["id2label"][str(i)] for i in range(400)]
    if any(not isinstance(label, str) or not label.isprintable() or not label for label in labels):
        raise ValueError("invalid class label")
    src = load_file(directory / "model.safetensors")
    dst = {}

    def layer(name, key):
        for suffix in (".weight", ".bias"):
            dst[name + suffix] = src.pop(key + suffix)

    layer("patch", "videomae.embeddings.patch_embeddings.projection")
    dst["patch.weight"] = dst["patch.weight"].transpose(1, 2).reshape(768, 1536)
    phase = np.arange(1568)[:, None] / np.power(10000.0, np.arange(384) / 384)
    table = np.stack((np.sin(phase), np.cos(phase)), axis=-1).reshape(1568, 768)
    dst["position"] = torch.from_numpy(table.astype(np.float32))
    for i in range(12):
        prefix = f"videomae.encoder.layer.{i}."
        block = f"block.{i}."
        layer(block + "norm1", prefix + "layernorm_before")
        layer(block + "norm2", prefix + "layernorm_after")
        attn = prefix + "attention.attention."
        for name in ("query", "key", "value"):
            proj = block + "attn." + name[0] + "_proj"
            dst[proj + ".weight"] = src.pop(attn + name + ".weight")
            dst[proj + ".bias"] = (
                torch.zeros(768) if name == "key" else src.pop(attn + name[0] + "_bias")
            )
        layer(block + "attn.out_proj", prefix + "attention.output.dense")
        layer(block + "fc1", prefix + "intermediate.dense")
        layer(block + "fc2", prefix + "output.dense")
    layer("fc_norm", "fc_norm")
    layer("classifier", "classifier")
    if src or dst["classifier.weight"].shape != (400, 768):
        raise ValueError("unexpected VideoMAE checkpoint")
    return dst, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    state, labels = convert(args.directory)
    save_gguf(
        args.output, state, "videomae-base-kinetics", args.f16, {"videomae.labels": labels}
    )


if __name__ == "__main__":
    main()
