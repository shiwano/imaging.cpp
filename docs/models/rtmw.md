# RTMW-L 384×288

[RTMW-L](https://github.com/open-mmlab/mmpose/blob/759b39c13fea6ba094afc1fa932f51dc1b11cbf9/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw_cocktail14.md) predicts 133 COCO-WholeBody keypoints per person. It uses the same 288 × 384 crop and single-pass inference as [DWPose-L](dwpose.md).

## Quick start

Save [rtmw-l-384-f32.gguf](https://huggingface.co/shiwano/rtmw-gguf/resolve/main/rtmw-l-384-f32.gguf) (recommended) or [rtmw-l-384-f16.gguf](https://huggingface.co/shiwano/rtmw-gguf/resolve/main/rtmw-l-384-f16.gguf) under `models/`.

```sh
build/cpu/imaging-cli -m models/rtmw-l-384-f32.gguf -i input.jpg -o output/pose
build/cpu/imaging-cli -m models/rtmw-l-384-f32.gguf -i pair.jpg -o output/pair \
  --box 0,0,280,158 --box 280,0,560,158 --no-face
```

Without boxes, the whole image is treated as one person. For multiple people, use the [RF-DETR example](dwpose.md#quick-start) with the RTMW GGUF for the pose step.

## Output

The CLI writes `poses.json` and `openpose.png`. See [keypoint order and drawing options](dwpose.md#output). RTMW-L divides the smaller SimCC peak by 8 and clips to [0, 1] using the [checkpoint's score range](https://huggingface.co/akore/rtmw-l-384x288/blob/b9c6ee33a186e3becb1ca8c2ed596bb22d14b1a4/config.json). The default drawing threshold is 0.3.

## Conversion

Download [model.safetensors](https://huggingface.co/akore/rtmw-l-384x288/blob/b9c6ee33a186e3becb1ca8c2ed596bb22d14b1a4/model.safetensors). Use Python with PyTorch, NumPy and safetensors.

```sh
python scripts/convert/dwpose.py model.safetensors rtmw-l-384-f32.gguf --rtmw
python scripts/convert/dwpose.py model.safetensors rtmw-l-384-f16.gguf --rtmw --f16
```

See [reference comparisons](../testing.md#rtmw-l) and [backend results](../backends.md#rtmw-l).
