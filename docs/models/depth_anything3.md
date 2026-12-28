# Depth Anything 3

Estimate relative Z depth and camera intrinsics from one image. Small video also reconstructs camera poses and 3D points across a shot.

| Model                                                                                                        | Recommended GGUF                                                                                                                               | Architecture                   |
| ------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ |
| [Small](https://huggingface.co/depth-anything/DA3-SMALL/tree/e08cab65ca0ec38e7826075418411ab90cab4da3)       | [depth-anything-3-small-f16.gguf](https://huggingface.co/shiwano/depth-anything-gguf/resolve/main/depth-anything-3-small-f16.gguf)             | `depth-anything-3-small`       |
| [Small video](https://huggingface.co/depth-anything/DA3-SMALL/tree/e08cab65ca0ec38e7826075418411ab90cab4da3) | [depth-anything-3-small-video-f32.gguf](https://huggingface.co/shiwano/depth-anything-gguf/resolve/main/depth-anything-3-small-video-f32.gguf) | `depth-anything-3-small-video` |
| [Base](https://huggingface.co/depth-anything/DA3-BASE/tree/f4a6c9b3c95e41c82048423d3493a81ec3fa810e)         | [depth-anything-3-base-f16.gguf](https://huggingface.co/shiwano/depth-anything-gguf/resolve/main/depth-anything-3-base-f16.gguf)               | `depth-anything-3-base`        |

## Run

Save a GGUF under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

```sh
build/cpu/imaging-cli -m models/depth-anything-3-small-f16.gguf -i input.png -o output/da3
```

`--input-size N` sets the long side in pixels (default 504, multiples of 14 from 14 to 896). Both dimensions round to the nearest multiple of 14. The short side must round to at least one patch. The [C API](../api.md) uses `image.estimate` and `input_size`.

## Outputs

Maps are float32 HWC at the original resolution.

| File              | Contents                                                                                                                       |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `depth.npy`       | One channel, `IMAGING_DEPTH_RELATIVE_Z`. Larger values indicate more distant surfaces.                                         |
| `confidence.npy`  | One channel, raw `depth_conf` (exp + 1). No validity mask is produced.                                                         |
| `points.npy`      | Camera-space XYZ, with X right, Y down and Z forward. Z equals depth. Both use the same unknown scale.                         |
| `intrinsics.json` | Row-major 3 × 3 camera matrix in pixels. The principal point is (width / 2, height / 2). Pixel centers are (x + 0.5, y + 0.5). |
| `depth.png`       | Grayscale preview.                                                                                                             |

## Video reconstruction

Use F32 (99.9 MiB) for the [best measured accuracy and speed](../backends.md#videoreconstruct). Choose [F16](https://huggingface.co/shiwano/depth-anything-gguf/resolve/main/depth-anything-3-small-video-f16.gguf) (51.1 MiB) for lower memory use.

Use FFmpeg and ffprobe on PATH. Pass one shot per run. Without `--reconstruct`, the video GGUF runs `image.estimate`.

```sh
build/cpu/imaging-cli -m models/depth-anything-3-small-video-f32.gguf -i shot.mp4 --reconstruct --window 4 -o output/shot
```

`video.reconstruct` accepts one or more frames. `--input-size` sets the long side (14–504 in multiples of 14, default 504). `--window` sets the maximum number of views (2–4, default 4). The last window uses the remaining frames without padding.

Each window uses its first view as reference. Adjacent windows share one frame. The earlier estimate supplies its pose and depth. The upper median of the old/new depth ratios scales the new depths and camera translations. Consecutive identical RGB frames reuse the preceding geometry. Drift can accumulate across windows. Split at cuts before inference.

Each run uses the first camera as the world origin, X right, Y down and Z forward. Translation, depth and points share an unknown scale. The CLI writes four float32 arrays per zero-based frame index `i` in presentation order.

| File               | Shape     | Contents                                                 |
| ------------------ | --------- | -------------------------------------------------------- |
| `depth_i.npy`      | H × W × 1 | Camera Z, `IMAGING_DEPTH_RELATIVE_Z`                     |
| `points_i.npy`     | H × W × 3 | World XYZ at each input pixel                            |
| `intrinsics_i.npy` | 3 × 3     | K in original pixels, centers at (x + 0.5, y + 0.5)      |
| `extrinsics_i.npy` | 3 × 4     | World to camera [R \| t], camera XYZ = R × world XYZ + t |

The CLI holds the decoded shot and all results in memory. Depth and points use 16 bytes per pixel per frame.

## Conversion

Save each linked checkpoint as `models/DA3-SMALL/model.safetensors` or `models/DA3-BASE/model.safetensors`. Use PyTorch and safetensors. Omit `--f16` for F32.

```sh
python scripts/convert/depth_anything3.py models/DA3-SMALL/model.safetensors models/depth-anything-3-small-f16.gguf --f16
python scripts/convert/depth_anything3.py models/DA3-SMALL/model.safetensors models/depth-anything-3-small-video-f32.gguf --video
python scripts/convert/depth_anything3.py models/DA3-SMALL/model.safetensors models/depth-anything-3-small-video-f16.gguf --video --f16
python scripts/convert/depth_anything3.py models/DA3-BASE/model.safetensors models/depth-anything-3-base-f16.gguf --f16
```

The converter omits the camera encoder and ray head. Only `--video` retains `cam_dec.fc_t` and `cam_dec.fc_qvec`.
