import argparse
import hashlib
import string
from pathlib import Path

import numpy as np
import sentencepiece as sp
import torch

from gguf_writer import save_gguf


def tokenizer(path):
    data = path.read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "1e5036bed065526c3c212dfbe288752391797c4bb1a284aa18c9a0b23fcaf8ec"
    ):
        raise ValueError("expected VideoPrism c4_en SentencePiece model")
    model = sp.SentencePieceProcessor(model_proto=data)
    normalizer = sp.SentencePieceNormalizer(model_proto=data)
    rules = normalizer.Decompile()
    lower, cased, ignorable = [], [], []
    for i in range(1, 0x110000):
        c = chr(i)
        replacement = " " if c.isspace() or c in string.punctuation else c.lower()
        # Python applies the Final_Sigma rule using Cased and Case_Ignorable.
        if ("AΣ" + c).lower()[1] == "σ":
            cased.append(c)
        elif ("AΣ" + c + "A").lower()[1] == "σ" and c not in string.punctuation:
            ignorable.append(c)
        if c != replacement:
            lower.append(c + replacement)
    return {
        "videoprism.canonical": lower,
        "videoprism.cased": cased,
        "videoprism.ignorable": ignorable,
        "videoprism.source": [x for x, _ in rules],
        "videoprism.target": [x for _, x in rules],
        "videoprism.tokens": [model.id_to_piece(i) for i in range(32000)],
        "videoprism.scores": np.array(
            [model.get_score(i) for i in range(32000)], dtype="<f4"
        ).view("<u4"),
    }


def convert(weights):
    state = {}

    def put(name, value):
        state[name] = torch.from_numpy(np.asarray(value, dtype=np.float32))

    def parameter(prefix, key, value):
        if key.endswith("/scale"):
            put(prefix + ".weight", value + 1)
        elif key.endswith("/kernel"):
            put(prefix + ".weight", value.T)
        elif key.endswith("/w"):
            matrix = value.reshape(768, -1)
            put(prefix + ".weight", matrix if key.endswith("/post/w") else matrix.T)
        elif key.endswith(("/bias", "/b")):
            put(prefix + ".bias", value.reshape(-1))
        else:
            raise ValueError(key)

    for tower, source, layers in [
        ("spatial", "vision_encoder/spatial_encoder/transformers_stack", 12),
        ("temporal", "vision_encoder/temporal_encoder/transformers_stack", 4),
        ("aux", "auxiliary_encoder/transformers_stack", 2),
        ("text", "text_encoder/unimodal_transformer", 12),
    ]:
        prefix = f"params/{source}/x_layers/"
        for key in weights.files:
            if not key.startswith(prefix):
                continue
            component = key[len(prefix) :].rsplit("/", 1)[0]
            name = {
                "layer_norm": "norm1",
                "ff_layer/layer_norm": "norm2",
                "ff_layer/ffn_layer1/linear": "fc1",
                "ff_layer/ffn_layer2/linear": "fc2",
                **{
                    f"self_attention/{p}": f"attn.{p}"
                    for p in ("query", "key", "value", "post")
                },
            }[component]
            values = weights[key]
            if len(values) != layers:
                raise ValueError(key)
            for i, value in enumerate(values):
                parameter(f"{tower}.{i}.{name}", key, value)

    pool = "params/contrastive_vision_pooler/pooling_attention"
    for prefix, source in [
        ("spatial.norm", "params/vision_encoder/spatial_ln"),
        ("temporal.norm", "params/vision_encoder/temporal_ln"),
        ("text.norm", "params/text_encoder/unimodal_ln"),
        ("pool.norm", pool + "_layer_norm"),
        ("patch", "params/vision_encoder/patch_projection/linear"),
        *((f"pool.{p}", f"{pool}/{p}") for p in ("query", "key", "value", "post")),
    ]:
        for key in weights.files:
            if key.startswith(source + "/"):
                parameter(prefix, key, weights[key])
    for tower in ("spatial", "temporal"):
        put(
            tower + ".position",
            weights[f"params/vision_encoder/{tower}_pos_emb/emb_var"].reshape(-1, 768),
        )
    put("pool.query_token", weights[pool + "_query"].reshape(768))
    scale = weights[pool + "/per_dim_scale/per_dim_scale"]
    put("pool.scale", np.logaddexp(0, scale) * (1.442695041 / 16))
    put("text.token.weight", weights["params/text_encoder/token_emb/emb_var"])
    put(
        "text.cls", weights["params/text_encoder/cls_emb"].reshape(768) * np.sqrt(768.0)
    )
    time = np.arange(64)[:, None] * np.exp(-np.arange(384) * np.log(10000) / 383)
    put("text.position", np.concatenate((np.sin(time), np.cos(time)), axis=1))
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    with np.load(args.checkpoint) as weights:
        state = convert(weights)
    save_gguf(
        args.output, state, "videoprism-lvt-base", args.f16, tokenizer(args.tokenizer)
    )


if __name__ == "__main__":
    main()
