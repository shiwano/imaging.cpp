# Video Depth Anything Small

[Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything) estimates relative inverse depth offline. The GGUF architecture is `video-depth-anything-small`.

## Quick start

Save [video-depth-anything-small-f32.gguf](https://huggingface.co/shiwano/video-depth-anything-gguf/resolve/main/video-depth-anything-small-f32.gguf) (recommended) or [video-depth-anything-small-f16.gguf](https://huggingface.co/shiwano/video-depth-anything-gguf/resolve/main/video-depth-anything-small-f16.gguf) (smaller download) in `models/`. Install `ffmpeg` and `ffprobe` on PATH.

```sh
build/cpu/imaging-cli -m models/video-depth-anything-small-f32.gguf -i input.mp4 -o output/depth
```

`--input-size` sets the target short side in multiples of 14 from 14 to 518 (default 518). The model rounds both dimensions to multiples of 14. Above a 1.78 aspect ratio it reduces the short side. A short side that rounds to zero is invalid.

## Output

`depth_0.npy`, `depth_1.npy`, … contain one nonnegative float32 array per decoded frame in presentation order, shaped (height, width, 1) at the original resolution. Larger values indicate nearer surfaces. Scale and offset vary across videos. Use the source timestamps for variable frame rates.

The CLI holds the full RGB8 input and F32 output in memory (7 bytes per pixel per frame). The [C API](../api.md) returns all maps together. Each run starts a new video.

## Convert weights

Download [video_depth_anything_vits.pth](https://huggingface.co/depth-anything/Video-Depth-Anything-Small/blob/256875362cff76724b920335dfb4b29dd611f66e/video_depth_anything_vits.pth) ([Apache-2.0](../../licenses/Video-Depth-Anything.txt)). The converter verifies the SHA-256 of this revision.

```sh
python scripts/convert/video_depth_anything.py video_depth_anything_vits.pth video-depth-anything-small-f32.gguf
python scripts/convert/video_depth_anything.py video_depth_anything_vits.pth video-depth-anything-small-f16.gguf --f16
```
