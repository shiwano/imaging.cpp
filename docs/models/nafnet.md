# NAFNet

Use [NAFNet](https://github.com/megvii-research/NAFNet) for image denoising (SIDD) or motion deblurring (GoPro).

## Quick start

Save one GGUF under `models/` and run the [CPU build](../building.md#cpu) from the repository root.

| Task | Checkpoint | F16 weights |
| --- | --- | --- |
| `image.denoise` | SIDD | [`nafnet-sidd-width32-f16.gguf`](https://huggingface.co/shiwano/nafnet-gguf/resolve/main/nafnet-sidd-width32-f16.gguf) |
| `image.denoise` | SIDD | [`nafnet-sidd-width64-f16.gguf`](https://huggingface.co/shiwano/nafnet-gguf/resolve/main/nafnet-sidd-width64-f16.gguf) |
| `image.deblur` | GoPro | [`nafnet-gopro-width32-f16.gguf`](https://huggingface.co/shiwano/nafnet-gguf/resolve/main/nafnet-gopro-width32-f16.gguf) |
| `image.deblur` | GoPro | [`nafnet-gopro-width64-f16.gguf`](https://huggingface.co/shiwano/nafnet-gguf/resolve/main/nafnet-gopro-width64-f16.gguf) |

```sh
build/cpu/imaging-cli -m models/nafnet-sidd-width32-f16.gguf -i noisy.png -o output/denoise
build/cpu/imaging-cli -m models/nafnet-gopro-width32-f16.gguf -i blurry.png -o output/deblur
```

## Output

`image.png` is RGB8 at the input resolution. The runtime zero-pads the right and bottom edges to multiples of 16 and crops the result. SIDD uses global average pooling. GoPro uses NAFNetLocal with a 384 px window at full resolution.

Inference processes the whole image. At 1920 × 1080, CUDA F16 workspace is 1.65 GiB for width32 and 3.14 GiB for width64. On CUDA and ROCm, the padded image must contain fewer than 33,554,432 pixels for width32 or 16,777,216 for width64.

## Convert weights

Save the checkpoints from [nyanko7/nafnet-models at 08e8c70](https://huggingface.co/nyanko7/nafnet-models/tree/08e8c701eb662688cccda3bf3074e90e902bcd3b) under `models/`. Run from the imaging.cpp repository root.

```sh
python scripts/convert/nafnet.py models/NAFNet-SIDD-width32.pth models/nafnet-sidd-width32-f16.gguf --f16
python scripts/convert/nafnet.py models/NAFNet-SIDD-width64.pth models/nafnet-sidd-width64-f16.gguf --f16
python scripts/convert/nafnet.py models/NAFNet-GoPro-width32.pth models/nafnet-gopro-width32-f16.gguf --f16
python scripts/convert/nafnet.py models/NAFNet-GoPro-width64.pth models/nafnet-gopro-width64-f16.gguf --f16
```

## Checkpoint SHA-256

```text
89c70e808d1783b6c07911306e106aaf0d4f7f3da8c61078b99ff7f8929a26f4  NAFNet-SIDD-width32.pth
cd685efaae01f7c4e9951f2deab05780079c8eb1e49ed664b72f6db04dabb445  NAFNet-SIDD-width64.pth
19394e6155d12ef6371d1d57496f87f0ec88f92bdffa27c0792690722d5d1a5c  NAFNet-GoPro-width32.pth
329d3ab4077b8d6b7ff61de376e483714667960bf85be027bf4335cda701196f  NAFNet-GoPro-width64.pth
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
