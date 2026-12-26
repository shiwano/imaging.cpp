# FGT + LAFC

Remove masked objects from a video with [FGT and LAFC](https://github.com/hitachinsk/FGT). The `fgt-lafc` GGUF contains both networks without the training-only edge head.

## Quick start

Save [fgt-lafc-f32.gguf](https://huggingface.co/shiwano/fgt-gguf/resolve/main/fgt-lafc-f32.gguf) (recommended) or [fgt-lafc-f16.gguf](https://huggingface.co/shiwano/fgt-gguf/resolve/main/fgt-lafc-f16.gguf) (smaller) under `models/`. Download the [RAFT Small](raft.md#quick-start) weights to the same directory.

Pass a single shot and a directory of [per-frame masks](../cli.md#video-inpainting). Install ffmpeg and ffprobe on PATH.

```sh
build/cuda/imaging-cli --backend cuda -m models/fgt-lafc-f32.gguf --flow-model models/raft-small-f32.gguf -i shot.mp4 --mask masks -o output/fgt
```

## Inference

LAFC completes bidirectional flow from RAFT Small. After gradient propagation and Poisson blending, FGT fills the remaining holes.

FGT uses a working size scaled to fit 432 pixels per side and 103,680 pixels in area before rounding each side to the nearest positive multiple of 24. RAFT runs at twice that width and height. LAFC takes three flow fields spaced three steps apart with reflected endpoints. FGT uses centers five frames apart, up to five neighbors on each side and references every ten frames outside the neighborhood. Overlapping predictions are averaged successively with equal weights. Each window is limited to 45,000 patch tokens. The working image is resized back before compositing.

## Convert weights

Save `fgt.pth.tar` and `lafc.pth.tar` from [hitachinsk/FGT](https://huggingface.co/hitachinsk/FGT/tree/04a50589778b622a4b0afc0edabe9450eea5b5bb) in `models/FGT/`. Use PyTorch and NumPy.

```sh
python scripts/convert/fgt.py models/FGT models/fgt-lafc-f16.gguf --f16
python scripts/convert/fgt.py models/FGT models/fgt-lafc-f32.gguf
```

[Upstream license](https://github.com/hitachinsk/FGT/blob/b6b01e3fc82931e050cf4d7062f3879f70677bad/LICENSE) · [C API](../api.md#inputs-and-tasks) · [Backend results](../backends.md#videoinpaint) · [All models](../../README.md#supported-models)
