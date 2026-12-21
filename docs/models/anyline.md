# Anyline

[Anyline](https://github.com/TheMistoAI/ComfyUI-Anyline) extracts line art from photos and illustrations. It combines MTEED predictions with fine lines from a Gaussian blur difference.

## Quick start

Save [anyline-f16.gguf](https://huggingface.co/shiwano/anyline-gguf/resolve/main/anyline-f16.gguf) under `models/` and run from the repository root.

```sh
build/cpu/imaging-cli -m models/anyline-f16.gguf -i input.jpg -o output/anyline
```

## Output

`image.lineart` returns one GRAY8 `image` (`image.png` in the CLI). White lines (255) appear on black (0), with intermediate intensities.

`--input-size N` (C API `input_size`) sets the shorter output side to 64–1280 px, default 1280. The longer side preserves the aspect ratio, rounded to the nearest pixel with ties to even. Outputs over 16384 px per side are rejected. Right and bottom edge padding to multiples of 64 is removed before blending.

## Convert weights

Download [MTEED.pth](https://huggingface.co/TheMistoAI/MistoLine/resolve/1d9d0b3d48b295cf70d80a0f839a3055672f8393/Anyline/MTEED.pth) to `models/`.

```sh
python scripts/convert/anyline.py models/MTEED.pth models/anyline-f16.gguf --f16
python scripts/convert/anyline.py models/MTEED.pth models/anyline-f32.gguf
```

The [MistoLine weight license](https://huggingface.co/TheMistoAI/MistoLine/blob/1d9d0b3d48b295cf70d80a0f839a3055672f8393/LICENSE.md) includes use restrictions and redistribution conditions.
