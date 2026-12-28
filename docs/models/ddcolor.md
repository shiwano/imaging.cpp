# DDColor Tiny

[DDColor Tiny](https://huggingface.co/piddnad/ddcolor_paper_tiny) predicts plausible colors for monochrome photos. The original colors are unknown.

## Quick start

Save one GGUF under `models/` and pass its filename to `-m`.

- [ddcolor-tiny-f16.gguf](https://huggingface.co/shiwano/ddcolor-gguf/resolve/main/ddcolor-tiny-f16.gguf) (105.3 MiB, recommended)
- [ddcolor-tiny-f32.gguf](https://huggingface.co/shiwano/ddcolor-gguf/resolve/main/ddcolor-tiny-f32.gguf) (209.9 MiB, faster in the [CPU and CUDA benchmarks](../backends.md#ddcolor-tiny))

```sh
build/cpu/imaging-cli -m models/ddcolor-tiny-f16.gguf -i photo.png -o output/colorized
```

## Output

`image.colorize` returns `image` as RGB8 at the input dimensions. The CLI writes `image.png`. GRAY8 and RGB8 with equal channels give identical results. For color inputs, only lightness is retained. RGBA8 alpha is ignored.

The [pipeline](https://github.com/piddnad/DDColor/blob/2adb63f2656ac41cbdf7b894cddd94121a3faf13/ddcolor/pipeline.py) resizes sRGB values in [0, 1] to 512 × 512 with bilinear interpolation. It converts to Lab, sets a* and b* to zero and converts back to RGB. Channel means are (0.485, 0.456, 0.406) and standard deviations are (0.229, 0.224, 0.225). Nearest-neighbor interpolation restores predicted a* and b* to the original dimensions. The final Lab-to-sRGB conversion uses the original L\*. Gamut clipping and RGB8 rounding can change measured lightness.

## Conversion

Install NumPy and PyTorch and download [pytorch_model.bin](https://huggingface.co/piddnad/ddcolor_paper_tiny/resolve/cf9fd99c1d7472689ec7413441c1b799a51866a3/pytorch_model.bin) ([Apache-2.0](../../licenses/DDColor.txt)).

```sh
python scripts/convert/ddcolor.py pytorch_model.bin ddcolor-tiny-f16.gguf --f16
python scripts/convert/ddcolor.py pytorch_model.bin ddcolor-tiny-f32.gguf
```
