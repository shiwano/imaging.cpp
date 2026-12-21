# MoGe-2 ViT-L Normal

Estimate metric depth, surface normals, 3D points, and camera intrinsics from a single image.

## Quick start

Save [`moge-2-vitl-normal-f16.gguf`](https://huggingface.co/shiwano/moge-gguf/resolve/main/moge-2-vitl-normal-f16.gguf) under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

```sh
build/cpu/imaging-cli -m models/moge-2-vitl-normal-f16.gguf -i input.png -o output/moge-2
```

| Field             | Value                |
| ----------------- | -------------------- |
| Task              | `image.estimate`     |
| GGUF architecture | `moge-2-vitl-normal` |

See [backend results](../backends.md#moge-2-vit-l-normal) for accuracy and performance measurements.

## Redistributing GGUF weights

The [MoGe-2](https://huggingface.co/microsoft/moge-2-vitl-normal) weights are for noncommercial use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Distribute converted GGUF weights under the same license. Retain upstream attribution and notices, link the source and license, and identify changes such as conversion to GGUF and F16 rounding.

## Options

`--tokens N` sets the target token count (default 1200, range 1–3600). The grid follows the input aspect ratio. Both dimensions must be positive and the grid must fit within 4096 patches.

The corresponding `imaging_request_set_int` key is `tokens`.

## Output

Maps use float32 HWC layout at the input resolution. The C API reports `IMAGING_DEPTH_METRIC_Z`.

| File                      | Contents                                                           |
| ------------------------- | ------------------------------------------------------------------ |
| `depth.npy`               | H × W × 1, camera-space Z                                          |
| `points.npy`              | H × W × 3, camera-space XYZ                                        |
| `normal.npy`              | H × W × 3, unit normals                                            |
| `mask.png`                | GRAY8, 255 for valid pixels and 0 for invalid pixels               |
| `intrinsics.json`         | 3 × 3 camera matrix in pixels, top-left pixel center at (0.5, 0.5) |
| `depth.png`, `normal.png` | Previews                                                           |

Invalid pixels have positive infinity in depth and points and zero in normals.

## Convert weights

Save [model.pt](https://huggingface.co/microsoft/moge-2-vitl-normal) as `models/model.pt`.

```sh
echo "280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01  models/model.pt" | sha256sum -c -
python scripts/convert/moge.py "models/model.pt" "models/moge-2-vitl-normal-f32.gguf"
```

[MoGe-3 ViT-L](moge3.md) · [Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
