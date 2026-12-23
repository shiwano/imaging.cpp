# Real-ESRGAN

Upscale a still image by 2× or 4× with RRDBNet or SRVGGNetCompact.

## Quick start

Save the GGUF for your variant under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

- [`realesrgan-x4plus-f16.gguf`](https://huggingface.co/shiwano/realesrgan-gguf/resolve/main/realesrgan-x4plus-f16.gguf)
- [`realesrgan-x2plus-f16.gguf`](https://huggingface.co/shiwano/realesrgan-gguf/resolve/main/realesrgan-x2plus-f16.gguf)
- [`realesrgan-x4plus-anime-6b-f16.gguf`](https://huggingface.co/shiwano/realesrgan-gguf/resolve/main/realesrgan-x4plus-anime-6b-f16.gguf)
- [`realesr-general-x4v3-f32.gguf`](https://huggingface.co/shiwano/realesrgan-gguf/resolve/main/realesr-general-x4v3-f32.gguf)
- [`realesr-animevideov3-f32.gguf`](https://huggingface.co/shiwano/realesrgan-gguf/resolve/main/realesr-animevideov3-f32.gguf)

```sh
build/cpu/imaging-cli -m models/realesrgan-x4plus-f16.gguf -i input.png -o output/realesrgan-x4plus
build/cpu/imaging-cli -m models/realesrgan-x2plus-f16.gguf -i input.png -o output/realesrgan-x2plus
build/cpu/imaging-cli -m models/realesrgan-x4plus-anime-6b-f16.gguf -i input.png -o output/realesrgan-x4plus-anime-6b
build/cpu/imaging-cli -m models/realesr-general-x4v3-f32.gguf -i input.png -o output/realesrgan
build/cpu/imaging-cli -m models/realesr-animevideov3-f32.gguf -i input.png -o output/realesrgan-anime
```

## Variants

| GGUF architecture            | Network         | Scale | Input          | Tile overlap per side | Checkpoint                                                                                                                                    |
| ---------------------------- | --------------- | ----- | -------------- | --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `realesrgan-x4plus`          | RRDBNet         | 4×    | General images | 64 px                 | [v0.1.0 / RealESRGAN_x4plus.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth)                       |
| `realesrgan-x2plus`          | RRDBNet         | 2×    | General images | 128 px                | [v0.2.1 / RealESRGAN_x2plus.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth)                       |
| `realesrgan-x4plus-anime-6b` | RRDBNet         | 4×    | Anime images   | 64 px                 | [v0.2.2.4 / RealESRGAN_x4plus_anime_6B.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth) |
| `realesr-animevideov3`       | SRVGGNetCompact | 4×    | Anime frames   | 18 px                 | [v0.2.5.0 / realesr-animevideov3.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth)             |
| `realesr-general-x4v3`       | SRVGGNetCompact | 4×    | General images | 34 px                 | [v0.2.5.0 / realesr-general-x4v3.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth)             |

The checkpoint determines the scale for `image.upscale`. Denoise strength interpolation is unavailable.

## Output

`image.png` is RGB8. Each dimension is exactly twice or four times the input dimension. For odd dimensions, x2plus uses reflection padding on the right or bottom before pixel-unshuffle and crops the output to size. A single-pixel axis repeats its only pixel.

The runtime tiles axes longer than 512 px for x2plus and 256 px for the other models. It keeps the full output in host memory.

## Convert weights

Save the linked checkpoints under `models/`. Run the checksum and conversion commands for your variant.

```sh
echo "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1  models/RealESRGAN_x4plus.pth" | sha256sum -c -
echo "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb  models/RealESRGAN_x2plus.pth" | sha256sum -c -
echo "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da  models/RealESRGAN_x4plus_anime_6B.pth" | sha256sum -c -
echo "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d  models/realesr-animevideov3.pth" | sha256sum -c -
echo "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292  models/realesr-general-x4v3.pth" | sha256sum -c -

python scripts/convert/realesrgan.py models/RealESRGAN_x4plus.pth models/realesrgan-x4plus-f32.gguf
python scripts/convert/realesrgan.py models/RealESRGAN_x2plus.pth models/realesrgan-x2plus-f32.gguf
python scripts/convert/realesrgan.py models/RealESRGAN_x4plus_anime_6B.pth models/realesrgan-x4plus-anime-6b-f32.gguf
python scripts/convert/realesrgan.py models/realesr-animevideov3.pth models/realesr-animevideov3-f32.gguf
python scripts/convert/realesrgan.py models/realesr-general-x4v3.pth models/realesr-general-x4v3-f32.gguf
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
