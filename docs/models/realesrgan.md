# Real-ESRGAN

Upscale a still image by 4× with SRVGGNetCompact.

## Quick start

Save the GGUF for your variant under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

- [`realesr-general-x4v3-f16.gguf`](https://huggingface.co/shiwano/realesrgan-gguf/resolve/main/realesr-general-x4v3-f16.gguf)
- [`realesr-animevideov3-f16.gguf`](https://huggingface.co/shiwano/realesrgan-gguf/resolve/main/realesr-animevideov3-f16.gguf)

```sh
build/cpu/imaging-cli -m models/realesr-general-x4v3-f16.gguf -i input.png -o output/realesrgan
build/cpu/imaging-cli -m models/realesr-animevideov3-f16.gguf -i input.png -o output/realesrgan-anime
```

| Field             | Value                                                                                    |
| ----------------- | ---------------------------------------------------------------------------------------- |
| Task              | `image.upscale`                                                                          |
| GGUF architecture | `realesr-general-x4v3`, `realesr-animevideov3`                                           |
| Weights           | See the [upstream release](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) |

## Variants

| Architecture           | Input          | Tile overlap per side |
| ---------------------- | -------------- | --------------------- |
| `realesr-general-x4v3` | General images | 34 px                 |
| `realesr-animevideov3` | Anime frames   | 18 px                 |

The checkpoint determines the variant. Denoise strength interpolation is unavailable.

## Output

`image.png` is RGB8 with four times the input width and height. The runtime tiles each axis longer than 256 px and keeps the full output in host memory.

## Convert weights

Save both `.pth` files from [v0.2.5.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) under `models/`. The loop converts both variants.

```sh
echo "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292  models/realesr-general-x4v3.pth" | sha256sum -c -
echo "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d  models/realesr-animevideov3.pth" | sha256sum -c -
for name in realesr-general-x4v3 realesr-animevideov3; do
  python scripts/convert/realesrgan.py "models/$name.pth" "models/$name-f32.gguf"
done
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
