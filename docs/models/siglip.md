# SigLIP Base 224

Encode an image as a unit vector for cosine similarity.

## Quick start

Save [`siglip-base-patch16-224-f16.gguf`](https://huggingface.co/shiwano/siglip-gguf/resolve/main/siglip-base-patch16-224-f16.gguf) under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

```sh
build/cpu/imaging-cli -m models/siglip-base-patch16-224-f16.gguf -i input.png -o output/siglip
```

| Field             | Value                     |
| ----------------- | ------------------------- |
| Task              | `image.embed`             |
| GGUF architecture | `siglip-base-patch16-224` |
| Weights           | Apache-2.0                |

## Input and output

The vision encoder takes a 224 × 224 bicubic resize of the entire image.
The CLI saves the L2-normalized `pooler_output` to `embedding.npy` as float32 with shape `(768,)`.
The dot product of two such vectors gives their cosine similarity.

In the C API, call `imaging_result_get_vector(result, "embedding", &data, &count)`. The result owns the 768 floats.

## Convert weights

Save [model.safetensors](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed) under `models/siglip-base-patch16-224/`. The converter extracts the vision encoder and pooling head.

```sh
echo "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8  models/siglip-base-patch16-224/model.safetensors" | sha256sum -c -
python scripts/convert/siglip.py "models/siglip-base-patch16-224/model.safetensors" "models/siglip-base-patch16-224-f32.gguf"
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
