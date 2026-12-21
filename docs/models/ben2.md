# BEN2 Base

Remove the background and optionally refine foreground colors.

## Quick start

Save [`ben2-base-f16.gguf`](https://huggingface.co/shiwano/ben2-gguf/resolve/main/ben2-base-f16.gguf) under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

```sh
build/cpu/imaging-cli -m models/ben2-base-f16.gguf -i input.png -o output/ben2
```

| Field             | Value         |
| ----------------- | ------------- |
| Task              | `image.matte` |
| GGUF architecture | `ben2-base`   |
| Weights           | MIT           |

## Options

| CLI                   | C API key for `imaging_request_set_int` | Values                |
| --------------------- | --------------------------------------- | --------------------- |
| `--input-size N`      | `input_size`                            | 1024 (default) or 512 |
| `--refine-foreground` | `refine_foreground`                     | 0 (default) or 1      |

The internal image is square. Using 512 reduces workspace and can change the predicted mask.

## Output

- `image.png` is RGBA8 at input resolution. By default, it retains the input RGB and replaces alpha.
- `mask.png` is the GRAY8 alpha channel, from 0 (transparent) to 255 (opaque).

Foreground refinement runs on the CPU and follows the upstream `refine_foreground=True` path. It skips the default min-max normalization, converts alpha to 8 bits at the internal resolution, and resizes it with bicubic interpolation.

## Convert weights

Save [model.safetensors](https://huggingface.co/PramaLLC/BEN2/tree/e48a20765fb421d19dcdb0bf3cc61e802ca5ec8f) under `models/BEN2/`.

```sh
echo "ea8b7907176a09667c86343dc7d00de6a6d871076cb90bb5f753618fd6fb3ebb  models/BEN2/model.safetensors" | sha256sum -c -
python scripts/convert/ben2.py "models/BEN2/model.safetensors" "models/ben2-base-f32.gguf"
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
