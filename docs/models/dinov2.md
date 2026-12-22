# DINOv2 Small

Encode images as unit vectors for cosine similarity search.

## Quick start

Save [`dinov2-small-f16.gguf`](https://huggingface.co/shiwano/dinov2-gguf/resolve/main/dinov2-small-f16.gguf) under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

```sh
build/cpu/imaging-cli -m models/dinov2-small-f16.gguf -i input.png -o output/image
```

| Field             | Value          |
| ----------------- | -------------- |
| Task              | `image.embed`  |
| GGUF architecture | `dinov2-small` |
| Weights           | Apache-2.0     |

## Input and output

The encoder resizes the short edge to 256 px with bicubic filtering, preserves the aspect ratio and takes a 224 × 224 center crop. It applies ImageNet normalization and encodes 16 × 16 patches of 14 × 14 pixels.

`embedding.npy` contains the L2-normalized final CLS token as a float32 vector of shape `(384,)`. In the C API, use `imaging_result_get_vector(result, "embedding", &data, &count)`.

Rank images by descending dot product with the query embedding. Use the same model for all images.

## Convert weights

Save [`model.safetensors`](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) under `models/dinov2-small/`.

```sh
python scripts/convert/dinov2.py models/dinov2-small/model.safetensors models/dinov2-small-f16.gguf --f16
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
