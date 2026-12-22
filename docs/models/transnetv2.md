# TransNet V2

Detect shot boundaries with the single-frame head of [TransNet V2](https://github.com/soCzech/TransNetV2). The GGUF architecture is `transnetv2`.

## Quick start

Save [transnetv2-f32.gguf](https://huggingface.co/shiwano/transnetv2-gguf/resolve/main/transnetv2-f32.gguf) (recommended) or [transnetv2-f16.gguf](https://huggingface.co/shiwano/transnetv2-gguf/resolve/main/transnetv2-f16.gguf) (smaller file and workspace) under `models/`. Install FFmpeg with `ffmpeg` on PATH.

```sh
build/cpu/imaging-cli -m models/transnetv2-f32.gguf -i input.mp4 --score-threshold 0.5 -o output/shots
```

The CLI decodes the first video stream into memory at 48 × 27 RGB8, preserving frame order and count. Each decoded frame uses 3,888 bytes. For variable frame rates, use the original frame timestamps to map indices to time.

## Output

`shots.json` contains the threshold, one probability per decoded frame and inclusive, zero-based shot intervals.

```json
{
  "threshold": 0.5,
  "probabilities": [0.01, 0.99, 0.01, 0.02],
  "shots": [
    [0, 1],
    [2, 3]
  ]
}
```

A probability strictly above the threshold marks a transition frame. The first frame of a transition ends the preceding shot. The next shot starts at the first subsequent non-transition frame. Leading transition frames are skipped. A final transition produces no extra shot. If all frames exceed the threshold, the single interval spans the video.

The [C API](../api.md#inputs-and-tasks) returns the probabilities before thresholding. Inference uses 100-frame windows with a stride of 50. It repeats the first frame 25 times and the last frame 25–74 times, retains indices 25–74 of each window and trims the result to the input length.

## Convert weights

Use the [MIT-licensed source and checkpoint](https://github.com/soCzech/TransNetV2/tree/85cef72af9a916bdfd7cc94a670c9cdfbf12d1ed). Install Git LFS, TensorFlow and PyTorch. Run from the imaging.cpp root.

```sh
git clone https://github.com/soCzech/TransNetV2.git
git -C TransNetV2 checkout 85cef72af9a916bdfd7cc94a670c9cdfbf12d1ed
git -C TransNetV2 lfs pull
python TransNetV2/inference-pytorch/convert_weights.py --tf_weights TransNetV2/inference/transnetv2-weights
python scripts/convert/transnetv2.py transnetv2-pytorch-weights.pth transnetv2-f32.gguf
python scripts/convert/transnetv2.py transnetv2-pytorch-weights.pth transnetv2-f16.gguf --f16
```
