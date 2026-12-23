# RAFT Small

[Torchvision RAFT Small C_T_V2](https://github.com/pytorch/vision/blob/78839c2b06c83c6cfb5c4da692ffb331bbd4c4cc/torchvision/models/optical_flow/raft.py) estimates forward optical flow. The GGUF architecture is `raft-small`.

## Quick start

Save [raft-small-f32.gguf](https://huggingface.co/shiwano/raft-gguf/resolve/main/raft-small-f32.gguf) under `models/`. Use two images with the same dimensions.

```sh
build/cpu/imaging-cli -m models/raft-small-f32.gguf -i first.png --next second.png -o output
```

## Output

The point (x, y) in the first image maps to (x + flow_x, y + flow_y) in the second. The CLI saves `flow_x.npy` and `flow_y.npy` as float32 arrays of shape (height, width, 1). The [C API](../api.md#inputs-and-tasks) returns the same values in pixels. Right and down are positive.

## Inference

RGB8 values are normalized to [−1, 1]. Right and bottom edge replication rounds each dimension up to a multiple of 8 with a minimum of 128. The model computes all-pairs correlations at 1/8 resolution and applies three 2×2 average pooling stages. Each of 12 ConvGRU updates samples a 7×7 neighborhood per level with bilinear interpolation and zero padding. The final flow is bilinearly upsampled with aligned corners, multiplied by 8 and cropped to the input size.

For padded dimensions 8W × 8H, the largest padded correlation tensor requires W × H × (W + 16) × (H + 16) F32 elements. Inference rejects counts above 2³¹ − 1. Check [workspace measurements](../backends.md#videoflow) before processing large images.

## Convert weights

Use PyTorch, Torchvision and NumPy. Download [the BSD-3-Clause checkpoint](https://huggingface.co/hr16/RAFT-v2/blob/eaa9b8025e8af899e64b1c72f38bc3c74e54b711/raft_small_C_T_V2-01064c6d.pth).

```sh
python scripts/convert/raft.py raft_small_C_T_V2-01064c6d.pth raft-small-f32.gguf
python scripts/convert/raft.py raft_small_C_T_V2-01064c6d.pth raft-small-f16.gguf --f16
```
