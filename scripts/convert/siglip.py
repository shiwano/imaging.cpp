import argparse
import json
from pathlib import Path

import numpy as np
from gguf_writer import save_gguf
from safetensors.torch import load_file


def tokenizer_metadata(path):
    tokenizer = json.loads(path.read_text(encoding="utf-8"))
    model = tokenizer["model"]
    vocab = model["vocab"]
    if model["type"] != "BPE" or not model["byte_fallback"] or len(vocab) != 256000:
        raise ValueError("Expected Gemma BPE tokenizer")
    if vocab["<pad>"] != 0 or vocab["<eos>"] != 1:
        raise ValueError("Unexpected special tokens")
    merges = [(vocab[a], vocab[b], vocab[a + b]) for a, b in model["merges"]]
    added = [item["id"] for item in tokenizer["added_tokens"]]
    lower = [c + c.lower() for c in map(chr, range(0x110000)) if c != c.lower()]
    return {
        "tokenizer.ggml.tokens": sorted(vocab, key=vocab.get),
        "siglip2.merges": np.array(merges, dtype=np.uint32),
        "siglip2.added": np.array(added, dtype=np.uint32),
        "siglip2.lower": lower,
    }


def convert(state, config):
    if (
        config["model_type"] != "siglip"
        or config["text_config"]["vocab_size"] != 256000
    ):
        raise ValueError("Expected SigLIP 2 FixRes")
    meta = {
        "siglip2.image_size": config["vision_config"].get("image_size", 224),
        "siglip2.patch_size": config["vision_config"].get("patch_size", 16),
        "siglip2.logit_scale": state["logit_scale"].item(),
        "siglip2.logit_bias": state["logit_bias"].item(),
    }
    for tower in ("vision", "text"):
        cfg = config[tower + "_config"]
        for key, default in dict(
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
        ).items():
            meta[f"siglip2.{tower}.{key}"] = cfg.get(key, default)
    out = {}
    for name, value in state.items():
        if not name.startswith(("vision_model.", "text_model.")):
            continue
        name = name.replace("_model.", ".").replace(".encoder.", ".")
        name = name.replace("embeddings.position_embedding.weight", "position")
        if name.startswith("vision.head.attention.in_proj_"):
            for key, part in zip("qkv", value.chunk(3)):
                out[f"vision.head.attention.{key}_proj.{name.split('_')[-1]}"] = part
        else:
            out[name] = value
    for tower in ("vision", "text"):
        dim = meta[f"siglip2.{tower}.hidden_size"]
        length = (
            (meta["siglip2.image_size"] // meta["siglip2.patch_size"]) ** 2
            if tower == "vision"
            else 64
        )
        if out[f"{tower}.position"].shape != (length, dim):
            raise ValueError(f"Invalid {tower} position embedding")
    return out, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    directory = args.checkpoint.parent
    state, meta = convert(
        load_file(args.checkpoint),
        json.loads((directory / "config.json").read_text(encoding="utf-8")),
    )
    meta.update(tokenizer_metadata(directory / "tokenizer.json"))
    save_gguf(args.output, state, "siglip2", args.f16, meta)


if __name__ == "__main__":
    main()
