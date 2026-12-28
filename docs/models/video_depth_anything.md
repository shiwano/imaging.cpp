# Video Depth Anything Small

[Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) estimates depth offline. Choose a checkpoint by output type.

## Quick start

Install `ffmpeg` and `ffprobe` on PATH. Save a GGUF in `models/`.

- Metric Z — [metric-video-depth-anything-small-f32.gguf](https://huggingface.co/shiwano/video-depth-anything-gguf/resolve/main/metric-video-depth-anything-small-f32.gguf) (recommended) or [metric-video-depth-anything-small-f16.gguf](https://huggingface.co/shiwano/video-depth-anything-gguf/resolve/main/metric-video-depth-anything-small-f16.gguf) (smaller download)
- Relative inverse depth — [video-depth-anything-small-f32.gguf](https://huggingface.co/shiwano/video-depth-anything-gguf/resolve/main/video-depth-anything-small-f32.gguf) (recommended) or [video-depth-anything-small-f16.gguf](https://huggingface.co/shiwano/video-depth-anything-gguf/resolve/main/video-depth-anything-small-f16.gguf) (smaller download)

```sh
build/cpu/imaging-cli -m models/metric-video-depth-anything-small-f32.gguf -i input.mp4 -o metric
build/cpu/imaging-cli -m models/video-depth-anything-small-f32.gguf -i input.mp4 -o output/depth
```

`--input-size` sets the target short side in multiples of 14 from 14 to 518 (default 518). The model rounds both dimensions to multiples of 14. Above a 1.78 aspect ratio it reduces the short side. A short side that rounds to zero is invalid.

## Output

`depth_0.npy`, `depth_1.npy`, … contain one nonnegative float32 array per decoded frame in presentation order, shaped (height, width, 1) at the original resolution. Use the source timestamps for variable frame rates.

- `metric-video-depth-anything-small` returns [camera Z](https://github.com/DepthAnything/Video-Depth-Anything/blob/4f5ae23172ba60fd7bc11ef671cca678842c7072/run.py#L85-L95) in [meters](https://github.com/DepthAnything/Video-Depth-Anything/issues/65#issuecomment-3018287076). Larger values indicate farther surfaces.
- `video-depth-anything-small` returns relative inverse depth. Larger values indicate nearer surfaces. Scale and offset vary across videos.

The CLI holds the full RGB8 input and F32 output in memory (7 bytes per pixel per frame). The [C API](../api.md) returns all maps together. Each run starts a new video.

## Convert weights

Download [metric_video_depth_anything_vits.pth](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small/blob/273d090f2ce17df50c2872d82c8322c45da5b4dd/metric_video_depth_anything_vits.pth) or [video_depth_anything_vits.pth](https://huggingface.co/depth-anything/Video-Depth-Anything-Small/blob/256875362cff76724b920335dfb4b29dd611f66e/video_depth_anything_vits.pth) ([Apache-2.0](../../licenses/Video-Depth-Anything.txt)). The converter verifies the SHA-256 of each checkpoint.

```sh
python scripts/convert/video_depth_anything.py metric_video_depth_anything_vits.pth metric-video-depth-anything-small-f32.gguf
python scripts/convert/video_depth_anything.py metric_video_depth_anything_vits.pth metric-video-depth-anything-small-f16.gguf --f16
python scripts/convert/video_depth_anything.py video_depth_anything_vits.pth video-depth-anything-small-f32.gguf
python scripts/convert/video_depth_anything.py video_depth_anything_vits.pth video-depth-anything-small-f16.gguf --f16
```
