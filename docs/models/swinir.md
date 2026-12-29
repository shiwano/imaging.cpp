# SwinIR

[SwinIR-M](https://github.com/JingyunLiang/SwinIR) reduces JPEG compression artifacts in color images. Each colorCAR checkpoint targets one JPEG quality. Select the closest available quality when encoding settings are known. The model does not estimate quality.

## Quick start

Download a [recommended F16 GGUF](../backends.md#swinir) (24.0 MiB each) to `models/`.

| JPEG quality | GGUF |
| ---: | --- |
| 10 | [swinir-jpeg10-f16.gguf](https://huggingface.co/shiwano/swinir-gguf/resolve/main/swinir-jpeg10-f16.gguf) |
| 20 | [swinir-jpeg20-f16.gguf](https://huggingface.co/shiwano/swinir-gguf/resolve/main/swinir-jpeg20-f16.gguf) |
| 30 | [swinir-jpeg30-f16.gguf](https://huggingface.co/shiwano/swinir-gguf/resolve/main/swinir-jpeg30-f16.gguf) |
| 40 | [swinir-jpeg40-f16.gguf](https://huggingface.co/shiwano/swinir-gguf/resolve/main/swinir-jpeg40-f16.gguf) |

```sh
build/cpu/imaging-cli -m models/swinir-jpeg20-f16.gguf -i photo.jpg -o output/dejpeg
```

## Output

`image.dejpeg` returns `image` (RGB8) at the input dimensions. The CLI writes `image.png`. GRAY8 is replicated across channels. RGBA8 alpha is ignored.

The model processes the full image without tiling. The right and bottom edges are mirrored to the next strictly larger multiple of 7. For sides of 2 or 3 pixels, the model reflects the extended edge to reach 7. A single pixel is repeated. The graph uses 7 × 7 windows with alternating shifts of 0 and 3 pixels. The output is cropped to the input size. Working memory grows with padded pixel count. The session returns `IMAGING_ERR_INVALID_ARGUMENT` if the padded pixel count times 540 exceeds 2,147,483,647. CUDA and ROCm also limit the padded image to 65,535 windows.

## Conversion

Download the [v0.0 colorCAR weights](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0) ([Apache-2.0](../../licenses/SwinIR.txt)). The converter checks the SHA-256 for the specified quality. Use PyTorch and NumPy.

```sh
q=20
checkpoint="006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg${q}.pth"
python scripts/convert/swinir.py "$checkpoint" "swinir-jpeg${q}-f32.gguf" --quality "$q"
python scripts/convert/swinir.py "$checkpoint" "swinir-jpeg${q}-f16.gguf" --quality "$q" --f16
```
