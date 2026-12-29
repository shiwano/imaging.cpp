# RTMPose-m WholeBody 256×192

[RTMPose-m](https://github.com/open-mmlab/mmpose/tree/759b39c13fea6ba094afc1fa932f51dc1b11cbf9/projects/rtmpose) estimates 133 COCO-WholeBody keypoints per person. Each box is expanded by 1.25, padded to a 3:4 aspect ratio and sampled at 192 × 256 with a black border. Inference uses one pass per box without flip testing.

## Quick start

Save [rtmpose-m-256-f32.gguf](https://huggingface.co/shiwano/rtmpose-gguf/resolve/main/rtmpose-m-256-f32.gguf) (recommended) or [rtmpose-m-256-f16.gguf](https://huggingface.co/shiwano/rtmpose-gguf/resolve/main/rtmpose-m-256-f16.gguf) under `models/`.

```sh
build/cpu/imaging-cli -m models/rtmpose-m-256-f32.gguf -i input.jpg -o output/pose
build/cpu/imaging-cli -m models/rtmpose-m-256-f32.gguf -i pair.jpg -o output/pair \
  --box 130,10,185,148 --box 377,10,430,148
```

Without boxes the full image is treated as one person. For multiple people, use the [RF-DETR Nano example](dwpose.md#quick-start) with the RTMPose GGUF for the pose step. Skip pose inference when there are no detections.

## Output

`image.pose` uses the [DWPose output format](dwpose.md#output), including keypoint order, raw SimCC scores in `poses.json` and the original-size ControlNet image in `openpose.png`.

## Conversion

Download [rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth) from OpenMMLab. Use Python 3.14, PyTorch 2.12 and NumPy 2 from the imaging.cpp repository root.

```sh
python scripts/convert/dwpose.py rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth rtmpose-m-256-f32.gguf --rtmpose
python scripts/convert/dwpose.py rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth rtmpose-m-256-f16.gguf --rtmpose --f16
```

See [reference comparisons](../testing.md#rtmpose-m) and [backend results](../backends.md#rtmpose-m).
