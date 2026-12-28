# VideoMAE Base Kinetics-400

Classify the action at the start of a clip with `video.classify`. The [weights](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics) are for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Quick start

Save [videomae-base-kinetics-f16.gguf](https://huggingface.co/shiwano/videomae-gguf/resolve/main/videomae-base-kinetics-f16.gguf) under `models/`. Install FFmpeg and ffprobe.

```sh
build/cpu/imaging-cli -m models/videomae-base-kinetics-f16.gguf -i clip.mp4 -o output/clip
jq '.[:3]' output/clip/classes.json
```

## Input and output

The `videomae-base-kinetics` model uses one clip and one crop. It samples frames 0, 4, …, 60 in presentation order regardless of FPS or PTS. Short clips repeat the last sampled frame until there are 16 frames. Later frames are ignored. Trim the input to classify another interval.

Each RGB8 frame is resized with bilinear filtering to a short edge of 224 pixels, center-cropped to 224 × 224 and normalized with ImageNet mean and standard deviation.

`classes.json` contains 400 objects sorted by descending softmax probability, then ascending class ID. Each has a zero-based `class_id`, the Kinetics-400 `label` and a `score` in [0, 1]. The [C API](../api.md) returns `class_probabilities` in class ID order.

## Convert weights

Save `config.json` and `model.safetensors` from [MCG-NJU/videomae-base-finetuned-kinetics](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics/tree/488eb9a0565f257b32866000305c8178965eb9f6) in `checkpoint/`. Install PyTorch, NumPy and safetensors.

```sh
python scripts/convert/videomae.py checkpoint videomae-base-kinetics-f16.gguf --f16
```

[Upstream](https://github.com/MCG-NJU/VideoMAE) · [Backend results](../backends.md#videoclassify) · [All models](../../README.md#supported-models)
