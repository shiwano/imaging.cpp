# CoTracker3 offline

Track points from the first frame through a clip with `video.track_points`. The [weights](https://huggingface.co/facebook/cotracker3) are for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Quick start

Save [cotracker3-offline-f16.gguf](https://huggingface.co/shiwano/cotracker3-gguf/resolve/main/cotracker3-offline-f16.gguf) under `models/`. Install FFmpeg and ffprobe.

```sh
build/cpu/imaging-cli -m models/cotracker3-offline-f16.gguf -i clip.mp4 \
    --point 40,96 --point 15,21 -o output/clip
```

## Input and output

Specify 1–256 integer pixel coordinates on frame zero. Both dimensions must be 2–16384 pixels. Coordinates start at (0, 0) in the top left. X increases rightward and Y downward.

`point_tracks.npy` is a float32 array of shape `(frames, points, 3)` in presentation and argument order. Each entry contains `(x, y, visible)` in original pixel coordinates. The first frame returns the supplied coordinates with visibility 1. Later frames use 1 for visibility probability above 0.9 and 0 otherwise. Coordinates are retained during occlusion and can lie outside the image.

The `cotracker3-offline` graph uses all frames at 512 × 384, a 6 × 6 support grid and six refinement iterations. Each run starts a new clip. Chunk boundaries preserve the full temporal attention window. Memory grows quadratically with clip length. The indexing limit is 1,028 frames for one point and 868 frames for 256 points. Available memory can impose a lower limit.

## Convert weights

Download [scaled_offline.pth](https://huggingface.co/facebook/cotracker3/blob/bf55ea50d4390e1820a267f131cd6587240fb2c5/scaled_offline.pth). Install PyTorch and NumPy.

```sh
python scripts/convert/cotracker3.py scaled_offline.pth cotracker3-offline-f16.gguf --f16
```

[Upstream](https://github.com/facebookresearch/co-tracker) · [C API](../api.md) · [Backend results](../backends.md#videotrack_points) · [All models](../../README.md#supported-models)
