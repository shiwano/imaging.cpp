# SigLIP 2 Base 256

Encode images and text as unit vectors for cosine similarity.

## Quick start

Save [`siglip2-base-patch16-256-f16.gguf`](https://huggingface.co/shiwano/siglip-gguf/resolve/main/siglip2-base-patch16-256-f16.gguf) under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

```sh
build/cpu/imaging-cli -m models/siglip2-base-patch16-256-f16.gguf -i input.png -o output/image
build/cpu/imaging-cli -m models/siglip2-base-patch16-256-f16.gguf --text "A photo of a cat." -o output/text
```

| Field             | Value                       |
| ----------------- | --------------------------- |
| Tasks             | `image.embed`, `text.embed` |
| GGUF architecture | `siglip2`                   |
| Weights           | Apache-2.0                  |

## Input and output

The GGUF contains both encoders and the tokenizer.

`image.embed` resizes the entire image to 256 × 256 with bilinear filtering. `text.embed` lowercases UTF-8 input and encodes up to 63 Gemma BPE tokens followed by EOS and right padding to length 64.

Each command saves a normalized float32 vector of shape `(768,)` in `embedding.npy`. In the C API, use `imaging_result_get_vector(result, "embedding", &data, &count)`.

The dot product gives cosine similarity. For zero-shot classification, call `imaging_result_get_logit_params(result, &logit_scale, &logit_bias)` on either result. On `IMAGING_OK`, compute `sigmoid(exp(logit_scale) * dot + logit_bias)` per label. The getter returns `IMAGING_ERR_NOT_AVAILABLE` unless both `siglip2.logit_scale` and `siglip2.logit_bias` are finite float32 GGUF values.

## Convert weights

Save `model.safetensors`, `config.json`, and `tokenizer.json` from [google/siglip2-base-patch16-256](https://huggingface.co/google/siglip2-base-patch16-256/tree/3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab) under `models/siglip2-base-patch16-256/`.

```sh
python scripts/convert/siglip.py models/siglip2-base-patch16-256/model.safetensors models/siglip2-base-patch16-256-f16.gguf --f16
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
