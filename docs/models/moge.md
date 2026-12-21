# MoGe

Estimate metric depth, surface normals, 3D points, and camera intrinsics from a single image.

## Quick start

Save the GGUF for your variant under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

- [`moge-2-vitl-normal-f16.gguf`](https://huggingface.co/shiwano/moge-gguf/resolve/main/moge-2-vitl-normal-f16.gguf)
- [`moge-3-vitl-f16.gguf`](https://huggingface.co/shiwano/moge-gguf/resolve/main/moge-3-vitl-f16.gguf)

```sh
build/cpu/imaging-cli -m models/moge-2-vitl-normal-f16.gguf -i input.png -o output/moge-2
build/cpu/imaging-cli -m models/moge-3-vitl-f16.gguf -i input.png -o output/moge-3
```

Both models use the `image.estimate` task and return the same outputs.

| Model               | GGUF architecture    | Depth refinement                             |
| ------------------- | -------------------- | -------------------------------------------- |
| MoGe-2 ViT-L normal | `moge-2-vitl-normal` | None                                         |
| MoGe-3 ViT-L        | `moge-3-vitl`        | Sparse 3D refinement, three steps by default |

See [backend results](../backends.md#moge-3-vit-l) for accuracy and performance measurements.

## Redistributing GGUF weights

The [MoGe-2](https://huggingface.co/microsoft/moge-2-vitl-normal) and [MoGe-3](https://huggingface.co/microsoft/moge-3-vitl) weights are for noncommercial use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Distribute converted GGUF weights under the same license. Retain upstream attribution and notices, link the source and license, and identify changes such as conversion to GGUF and F16 rounding.

## Options

`--tokens N` sets the target token count (default 1200, range 1–3600). The grid follows the input aspect ratio. Both dimensions must be positive and the grid must fit within 4096 patches.

MoGe-3 accepts `--refine-steps N` (default 3). Set it to 0 to run only the base model. Each step builds a sparse voxel grid from the current estimate and updates the depth map. The runtime uses C++ for voxel indexing and ggml for the neural network. It does not require FlexGEMM or Triton.

The corresponding `imaging_request_set_int` keys are `tokens` and `refine_steps`. Only MoGe-3 accepts `refine_steps`.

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

### MoGe-2 ViT-L normal

Save [model.pt](https://huggingface.co/microsoft/moge-2-vitl-normal) as `models/model.pt`.

```sh
echo "280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01  models/model.pt" | sha256sum -c -
python scripts/convert/moge.py "models/model.pt" "models/moge-2-vitl-normal-f32.gguf"
```

### MoGe-3 ViT-L

Save [model.pt](https://huggingface.co/microsoft/moge-3-vitl/tree/cad1078e31a8f138e2d36af43f456832294eb814) as `models/moge-3-vitl.pt`.

```sh
echo "9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925  models/moge-3-vitl.pt" | sha256sum -c -
python scripts/convert/moge.py models/moge-3-vitl.pt models/moge-3-vitl-f32.gguf
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
