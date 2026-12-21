# Depth Anything 3

Estimate relative Z depth and camera intrinsics from one image.

| Model | F16 GGUF | Architecture |
| --- | --- | --- |
| [Small](https://huggingface.co/depth-anything/DA3-SMALL/tree/e08cab65ca0ec38e7826075418411ab90cab4da3) | [depth-anything-3-small-f16.gguf](https://huggingface.co/shiwano/depth-anything-gguf/resolve/main/depth-anything-3-small-f16.gguf) | `depth-anything-3-small` |
| [Base](https://huggingface.co/depth-anything/DA3-BASE/tree/f4a6c9b3c95e41c82048423d3493a81ec3fa810e) | [depth-anything-3-base-f16.gguf](https://huggingface.co/shiwano/depth-anything-gguf/resolve/main/depth-anything-3-base-f16.gguf) | `depth-anything-3-base` |

## Run

Save a GGUF under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

```sh
build/cpu/imaging-cli -m models/depth-anything-3-small-f16.gguf -i input.png -o output/da3
```

`--input-size N` sets the long side in pixels (default 504, multiples of 14 from 14 to 896). Both dimensions round to the nearest multiple of 14. The short side must round to at least one patch. The [C API](../api.md) uses `image.estimate` and `input_size`.

## Outputs

Maps are float32 HWC at the original resolution.

| File | Contents |
| --- | --- |
| `depth.npy` | One channel, `IMAGING_DEPTH_RELATIVE_Z`. Larger values indicate more distant surfaces. |
| `confidence.npy` | One channel, raw `depth_conf` (exp + 1). No validity mask is produced. |
| `points.npy` | Camera-space XYZ, with X right, Y down and Z forward. Z equals depth. Both use the same unknown scale. |
| `intrinsics.json` | Row-major 3 × 3 camera matrix in pixels. The principal point is (width / 2, height / 2). Pixel centers are (x + 0.5, y + 0.5). |
| `depth.png` | Grayscale preview. |

## Conversion

Save each linked checkpoint as `models/DA3-SMALL/model.safetensors` or `models/DA3-BASE/model.safetensors`. Use PyTorch and safetensors. Omit `--f16` for F32.

```sh
python scripts/convert/depth_anything3.py models/DA3-SMALL/model.safetensors models/depth-anything-3-small-f16.gguf --f16
python scripts/convert/depth_anything3.py models/DA3-BASE/model.safetensors models/depth-anything-3-base-f16.gguf --f16
```

The converter omits the camera encoder, ray head and camera translation and rotation projections.
