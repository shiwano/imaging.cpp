# MatAnyone2

[MatAnyone2](https://arxiv.org/abs/2512.11782) estimates a person's alpha in one shot from an initial mask. Architecture `matanyone2`, task `video.matte`.

## Quick start

Use [matanyone2-f32.gguf](https://huggingface.co/shiwano/matanyone2-gguf/resolve/main/matanyone2-f32.gguf) under `models/`. The weights are for [non-commercial use only](#license). For local conversion see [Convert weights](#convert-weights). Put ffmpeg and ffprobe on PATH.

```sh
build/cuda/imaging-cli --backend cuda -m models/sam3.1-video-f16.gguf -i shot.mkv --track --text person -o tracks
build/cuda/imaging-cli --backend cuda -m models/matanyone2-f32.gguf -i shot.mkv --mask tracks/mask-0-0.png -o matte
```

Select a visible first-frame track from [SAM 3.1](sam3.md#video-tracking) in `tracks.json`. For [SAM 2.1](sam2_1.md#video-tracking), use `--mask tracks/mask-0.png`. Supply a grayscale PNG at the decoded frame dimensions, 0 for background and 255 for the subject. Intermediate values are divided by 255. Indexed masks require extraction of the selected object first.

## Output

`alpha_0.npy` through `alpha_<N-1>.npy` contain float32 alpha in [0, 1] with shape (height, width, 1). The CLI retains the full RGB8 input and all alpha maps in memory.

Each request starts fresh. The runtime pads symmetrically with zeros to multiples of 16, placing any extra pixel on the right or bottom. It encodes the initial mask directly and refines the first frame ten times. Later frames use the previous prediction and up to 30 memory matches per pixel at 1/16 resolution. Memory retains the initial frame and four updates spaced five frames apart. Output is cropped to the input dimensions.

Padded area must be at most 3,728,270 pixels. Memory use includes full-resolution convolution columns and a quadratic affinity matrix at 1/16 resolution.

## Convert weights

Use PyTorch, safetensors and NumPy with [model.safetensors](https://huggingface.co/PeiqingYang/MatAnyone2/tree/40c894a6f68d1f55c86ab0de838d89dc61587930).

```sh
python scripts/convert/matanyone2.py model.safetensors models/matanyone2-f32.gguf
python scripts/convert/matanyone2.py model.safetensors models/matanyone2-f16.gguf --f16
```

## License

The [reference project](https://github.com/pq-yang/MatAnyone2/tree/0079197acd6d16a741f71558809c06c586c579e0) uses [S-Lab License 1.0](../../licenses/MatAnyone2.txt). The GGUF weights follow the same non-commercial terms under the [authors’ guidance for downstream conversions](https://github.com/pq-yang/MatAnyone2/issues/21#issuecomment-4724425986). Include the full license with redistributed weights. Contact the authors for commercial permission.

[Reference checks](../testing.md#matanyone2) · [Measurements](../backends.md#videomatte)
