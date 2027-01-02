# Command-line interface

[Build the CLI](building.md) and choose a [model](../README.md#supported-models). Run examples from the repository root.

## Download weights

For the inference example, save [`depth-anything-3-small-f16.gguf`](https://huggingface.co/shiwano/depth-anything-gguf/resolve/main/depth-anything-3-small-f16.gguf) under `models/`.

## Run inference

```sh
build/cpu/imaging-cli -m models/depth-anything-3-small-f16.gguf -i input.jpg -o output/da3
```

The CLI selects the task from the GGUF architecture. For [Real-ESRGAN](models/realesrgan.md) and [Real-CUGAN](models/real_cugan.md), the checkpoint also selects the scale (2× or 4×). Inputs include PNG or JPEG images, text, or both for SAM 3 and 3.1. [TransNet V2](models/transnetv2.md) and [RIFE](models/rife.md) accept video files with FFmpeg on PATH. [VideoMAE](models/videomae.md), [CoTracker3](models/cotracker3.md), RIFE, [VideoPrism](models/videoprism.md), [MatAnyone2](models/matanyone2.md), [FastDVDnet](models/fastdvdnet.md), [video inpainting](#video-inpainting), [Video Depth Anything](models/video_depth_anything.md), [SAM 3.1 text tracking](models/sam3.md#video-tracking), [SAM 2.1 tracking](models/sam2_1.md#video-tracking) and [RF-DETR tracking](models/rf_detr.md#video-tracking) require both ffmpeg and ffprobe for video. The CLI creates the output directory and refuses to overwrite result files.

For [MatAnyone2](models/matanyone2.md), pass one shot with `-i` and a first-frame grayscale mask with `--mask FILE`. The CLI writes `alpha_<index>.npy` for every frame, starting at zero.

For Video Depth Anything, the GGUF selects relative inverse depth or metric Z in meters. Both write one `depth_<index>.npy` per frame.

[TOPIQ-NR](models/topiq.md) writes `score.npy`, a float32 array of shape `(1,)`. Higher scores indicate better predicted quality.

[SwinIR](models/swinir.md) reduces JPEG artifacts and writes an RGB `image.png` at the input dimensions. Select the JPEG quality with the GGUF file.

[DDColor Tiny](models/ddcolor.md) colorizes a monochrome PNG or JPEG and writes an RGB `image.png` at the input dimensions.

| Option           | Default  | Description                                                                                                                           |
| ---------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `-m`, `--model`  | Required | GGUF file                                                                                                                             |
| `-i`, `--input`  |          | Input image or video, required except for `text.embed`                                                                                |
| `--text`         |          | Text for [SigLIP 2](models/siglip2.md) or [VideoPrism](models/videoprism.md), or a prompt with `-i` for [SAM 3 / 3.1](models/sam3.md) |
| `-o`, `--output` | Required | Output directory                                                                                                                      |
| `--backend`      | `cpu`    | `cpu`, `cuda`, `rocm`, `vulkan`, or `metal`                                                                                           |
| `--device`       | 0        | Backend device index                                                                                                                  |
| `--threads`      | 4        | CPU thread count                                                                                                                      |
| `--cpu-fallback` | Off      | Run unsupported GPU operations on the CPU                                                                                             |
| `--verbose`      | Off      | Write backend settings and ggml logs to stderr                                                                                        |
| `--benchmark N`  | Off      | Measure N runs after one warm-up, or the first N frames for SAM video tracking                                                        |
| `-h`, `--help`   |          | Show usage                                                                                                                            |

[GIT-base](models/git.md) takes `-i IMAGE` with COCO or `-i VIDEO` with VATEX and writes one English caption to `caption.txt`. Video input requires FFmpeg and ffprobe.

[VideoMAE](models/videomae.md) takes `-i VIDEO` and writes `classes.json` with all 400 class IDs, labels and softmax scores in descending score order. The CLI decodes up to 61 frames. Benchmark frame counts and FPS refer to the selected source frames, excluding repeated frames.

[VideoPrism-LvT-B](models/videoprism.md) accepts either `-i VIDEO` or `--text TEXT` and writes a 768-element float32 unit vector to `embedding.npy`. Video input needs ffprobe and FFmpeg. Benchmark frame counts and FPS refer to the selected source frames (up to 16).

[DINOv2 Small](models/dinov2.md) and [SigLIP 2](models/siglip2.md) write `embedding.npy` with 384 and 768 float32 elements respectively.

## Model options

| Option                                                      | Models                                                                                                                                                                                                                                                                                                                                                                                                   |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--noise-sigma N`                                           | [FastDVDnet](models/fastdvdnet.md) noise standard deviation in RGB8 units (5–55, default 30). Pass one shot with `-i`. Writes `frame-0.png` onwards. With `--benchmark`, `first_frame_ms` measures the first restored frame and `first_ms` the full first run.                                                                                                                                           |
| `--flow-model FILE --mask DIR [--track-id N]`               | [Video inpainting](#video-inpainting) with RAFT Small or SEA-RAFT and per-frame masks or SAM 3.1 tracks. Writes one RGB8 PNG per frame.                                                                                                                                                                                                                                                                  |
| `--iterations 4\|12`                                        | Flow updates for `--next` or `--flow-model`. SEA-RAFT defaults to 4. Use 12 with M for L. RAFT Small requires 12.                                                                                                                                                                                                                                                                                        |
| `--next FILE`                                               | Second image for [RAFT](models/raft.md#output) or [SEA-RAFT](models/sea_raft.md) (`flow_x.npy`, `flow_y.npy`) or [RIFE](models/rife.md#output) (`image.png`). Omit for constant-rate RIFE video input and 2× frame rate `video.avi`. Benchmark image pairs only.                                                                                                                                         |
| `--reconstruct`, `--window N`                               | [Depth Anything 3 Small video](models/depth_anything3.md#video-reconstruction). One shot per run, 2–4 frames per window (default 4). Requires ffmpeg and ffprobe.                                                                                                                                                                                                                                        |
| `--cut INDEX`                                               | [RIFE](models/rife.md#output) first frame of a new shot, zero-based, greater than zero. Repeat for multiple cuts.                                                                                                                                                                                                                                                                                        |
| `--track --text TEXT`, `--grounding-batch N`, `--history N` | [SAM 3.1 Video](models/sam3.md#video-tracking). Writes `tracks.json` and a PNG per visible track per frame. `--benchmark` reports inference time, FPS, weight, workspace, RGB input and output mask sizes.                                                                                                                                                                                               |
| `--track`, `--rebox INDEX,X0,Y0,X1,Y1`                      | [SAM 2.1 Video](models/sam2_1.md#video-tracking) with initial points or a box and optional later boxes. Writes one PNG mask per frame.                                                                                                                                                                                                                                                                   |
| `--track`                                                   | [RF-DETR Nano](models/rf_detr.md#video-tracking) with ByteTrack. Writes `tracks.json`. Incompatible with `--score-threshold` and `--benchmark`.                                                                                                                                                                                                                                                          |
| `--box X0,Y0,X1,Y1`, `--no-body`, `--no-hands`, `--no-face` | [DWPose-L](models/dwpose.md), [RTMPose-m](models/rtmpose.md) and [RTMW-L](models/rtmw.md) accept up to 300 boxes (default one full image) and write `poses.json` and `openpose.png`.                                                                                                                                                                                                                     |
| `--score-threshold S`                                       | 0–1. Default 0.3 for [pose drawing](models/dwpose.md#output), 0.9 for [YuNet](models/yunet.md#output) (`faces.json`), 0.4 for [SAM 3.1 video](models/sam3.md#video-tracking), 0.5 for [Face Landmarker](models/face_landmarker.md#output) (`face_landmarks.json`), [RF-DETR Nano](models/rf_detr.md#output), [SAM 3 / 3.1 images](models/sam3.md#output) and [TransNet V2](models/transnetv2.md#output). |
| `--tokens N`                                                | [MoGe-2](models/moge2.md), [MoGe-3](models/moge3.md)                                                                                                                                                                                                                                                                                                                                                     |
| `--refine-steps N`                                          | [MoGe-3](models/moge3.md#options)                                                                                                                                                                                                                                                                                                                                                                        |
| `--lower-bound N`, `--upper-bound N`, `--min-size N`        | [Anyline](models/anyline.md#output) fine-line filters.                                                                                                                                                                                                                                                                                                                                                   |
| `--input-size N`                                            | [Video Depth Anything](models/video_depth_anything.md), [Anyline](models/anyline.md), [Depth Anything 3](models/depth_anything3.md), [BEN2](models/ben2.md), [BiRefNet](models/birefnet.md), [ViTMatte](models/vitmatte.md)                                                                                                                                                                              |
| `--refine-foreground`                                       | [BEN2](models/ben2.md)                                                                                                                                                                                                                                                                                                                                                                                   |
| `--point X,Y`                                               | [CoTracker3 offline](models/cotracker3.md). Repeat for multiple first-frame points. Writes coordinates and visibility to `point_tracks.npy`.                                                                                                                                                                                                                                                             |
| `--point X,Y`, `--negative-point X,Y`, `--box X0,Y0,X1,Y1`  | [SAM ViT-B](models/sam.md), [SAM 2.1 Hiera Tiny](models/sam2_1.md)                                                                                                                                                                                                                                                                                                                                       |
| `--trimap-radius N`                                         | [ViTMatte](models/vitmatte.md)                                                                                                                                                                                                                                                                                                                                                                           |
| `--crop-padding N`                                          | [LaMa](models/lama.md#mask-crop)                                                                                                                                                                                                                                                                                                                                                                         |
| `--mask FILE`                                               | [MatAnyone2](models/matanyone2.md), [LaMa](models/lama.md), [ViTMatte](models/vitmatte.md)                                                                                                                                                                                                                                                                                                               |

Model guides describe accepted values, output filenames, and array layouts.

## Video inpainting

Use `--flow-model` with [LaMa](models/lama.md#video-inpainting) or [FGT + LAFC](models/fgt.md) to run `video.inpaint`. Process one shot at a time. The CLI decodes the entire clip into memory.

Pass `--mask DIR` with one grayscale PNG per decoded frame named `mask-0.png`, `mask-1.png`, etc. Each mask must match the frame dimensions. Nonzero pixels mark holes.

For [SAM 3.1 tracking output](models/sam3.md#video-tracking), use `--mask tracks --track-id 0`. The CLI reads `mask-FRAME-0.png` from that directory. Missing frames for the selected ID have empty masks. At least one matching PNG is required.

Output files are `frame-0.png`, `frame-1.png`, etc. Each RGB8 frame retains its original dimensions. Pixels outside the mask dilated by four 4-connected steps remain unchanged. An empty mask preserves the entire frame.

## Convert weights

Place the original checkpoint under `models/`. Each model guide lists the expected files.
Run the conversion once per variant and precision. The converters refuse to overwrite an existing file.

```sh
python scripts/convert/depth_anything3.py models/DA3-SMALL/model.safetensors models/depth-anything-3-small-f16.gguf --f16
```

The default is F32. With `--f16`, linear and convolution weights use F16. Biases, normalization parameters, and positional embeddings stay in F32.
The runtime reads tensor types from the GGUF file.

## Benchmark

```sh
build/cuda/imaging-cli -m models/depth-anything-3-small-f16.gguf -i input.jpg -o output/benchmark --backend cuda --benchmark 10
```

For SAM 2.1 tracking, `--benchmark N` processes up to N frames, saves every mask and reports first-frame latency, mean subsequent latency, overall fps and peak session workspace. Timings exclude video decoding and PNG output.

For other tasks, the CLI times `imaging_session_run` and saves the final result. It reports minimum, mean, maximum, and median time in milliseconds, plus weight and workspace sizes in bytes.
See [Testing](testing.md) for peak memory measurements.

## Exit codes

| Code | Meaning                                                                                    |
| ---- | ------------------------------------------------------------------------------------------ |
| 0    | Success                                                                                    |
| 1    | Load, file I/O, or inference failure, including requests rejected by `imaging_session_run` |
| 2    | Argument error detected by the CLI before inference                                        |

For example, `--refine-foreground` with BiRefNet returns 1 because the session rejects the request. The CLI rejects `--input-size 0` during argument parsing and returns 2.
