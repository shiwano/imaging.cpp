# DWPose-L 384×288

[DWPose](https://github.com/IDEA-Research/DWPose) estimates 133 COCO-WholeBody keypoints per person. Each box is centered, expanded by 1.25, padded to a 3:4 aspect ratio and sampled at 288 × 384 with a black border. Inference uses one pass per box without flip testing.

## Quick start

Save [dwpose-l-384-f32.gguf](https://huggingface.co/shiwano/dwpose-gguf/resolve/main/dwpose-l-384-f32.gguf) (recommended) or [dwpose-l-384-f16.gguf](https://huggingface.co/shiwano/dwpose-gguf/resolve/main/dwpose-l-384-f16.gguf) under `models/`.

```sh
build/cpu/imaging-cli -m models/dwpose-l-384-f32.gguf -i input.jpg -o output/pose
```

Without boxes the entire image is treated as one person, even if no person is present. For multiple people, run [RF-DETR Nano](rf_detr.md) separately and pass each person detection (`class_id` 1) as `--box X0,Y0,X1,Y1`. Use original pixel coordinates with exclusive right and bottom edges. Skip pose inference if the detector finds no people.

```sh
build/cpu/imaging-cli -m models/dwpose-l-384-f32.gguf -i pair.jpg -o output/pair \
  --box 0,0,280,158 --box 280,0,560,158 --no-face
```

To use RF-DETR boxes in Bash with jq:

```sh
build/cpu/imaging-cli -m models/rf-detr-nano-f16.gguf -i pair.jpg -o output/detect
boxes=()
while read -r box; do boxes+=(--box "$box"); done < <(
  jq -r '.[] | select(.class_id == 1) | .box | join(",")' output/detect/detections.json
)
if (( ${#boxes[@]} )); then
  build/cpu/imaging-cli -m models/dwpose-l-384-f32.gguf -i pair.jpg -o output/people "${boxes[@]}"
fi
```

## Output

- `poses.json` is an array in box order. Each object's `keypoints` array holds 133 `[x,y,score]` triples. Coordinates are floating-point pixels from the original image's top left and can fall outside it. The score is the smaller of the two SimCC peak values. Ignore coordinates with nonpositive scores.
- `openpose.png` is an original-size RGB ControlNet image on black. The renderer derives the neck from both shoulders, draws 18 body joints, hands and face, and omits the six foot landmarks. Only scores above `--score-threshold` (default 0.3) are drawn. Use `--no-body`, `--no-hands` or `--no-face` to omit layers. Drawing options leave the JSON unchanged.

| Zero-based indices | Keypoints  |
| ------------------ | ---------- |
| 0–16               | COCO body  |
| 17–22              | Feet       |
| 23–90              | Face       |
| 91–111             | Left hand  |
| 112–132            | Right hand |

## Conversion

Download [dw-ll_ucoco_384.pth](https://huggingface.co/yzd-v/DWPose/blob/1a7144101628d69ee7a3768d1ee3a094070dc388/dw-ll_ucoco_384.pth). Use Python 3.14 with PyTorch 2.12 and NumPy 2.

```sh
python scripts/convert/dwpose.py dw-ll_ucoco_384.pth dwpose-l-384-f32.gguf
python scripts/convert/dwpose.py dw-ll_ucoco_384.pth dwpose-l-384-f16.gguf --f16
```

See [reference comparisons](../testing.md#dwpose-l) and [backend results](../backends.md#dwpose-l).
