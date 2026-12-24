# Anyline

[Anyline](https://github.com/TheMistoAI/ComfyUI-Anyline) extracts line art from photos and illustrations. It combines MTEED predictions with fine lines from a Gaussian blur difference.

## Quick start

Save [anyline-f32.gguf](https://huggingface.co/shiwano/anyline-gguf/resolve/main/anyline-f32.gguf) under `models/` and run from the repository root.

```sh
build/cpu/imaging-cli -m models/anyline-f32.gguf -i input.jpg -o output/anyline
```

## Output

`image.lineart` returns one GRAY8 `image` (`image.png` in the CLI). White lines (255) appear on black (0), with intermediate intensities.

`--input-size N` (C API `input_size`) sets the shorter output side to 64–1280 px, default 1280. The longer side preserves the aspect ratio, rounded to the nearest pixel with ties to even. Outputs over 16384 px per side are rejected. Right and bottom edge padding to multiples of 64 is removed before blending.

Before blending, Anyline keeps fine-line intensities in the inclusive range `--lower-bound` to `--upper-bound` (0–255, defaults 0 and 255). It then removes 4-connected components smaller than `--min-size` pixels (default 12, 0 disables removal). These filters leave the MTEED layer unchanged.

Use `imaging_request_set_int` with `lower_bound`, `upper_bound` and `min_size`. Each update must preserve `0 <= lower_bound <= upper_bound <= 255` and `min_size >= 0`.

## Convert weights

Download [MTEED.pth](https://huggingface.co/TheMistoAI/MistoLine/resolve/1d9d0b3d48b295cf70d80a0f839a3055672f8393/Anyline/MTEED.pth) to `models/`.

```sh
python scripts/convert/anyline.py models/MTEED.pth models/anyline-f32.gguf
```

The [MistoLine weight license](https://huggingface.co/TheMistoAI/MistoLine/blob/1d9d0b3d48b295cf70d80a0f839a3055672f8393/LICENSE.md) includes use restrictions and redistribution conditions.
