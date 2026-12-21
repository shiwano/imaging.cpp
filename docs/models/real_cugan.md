# Real-CUGAN

Upscale anime images with the conservative checkpoints from [bilibili/ailab](https://github.com/bilibili/ailab/tree/2799af78ef105b414cc4b796c67c8511acdcdf6f/Real-CUGAN).

## Quick start

Save a GGUF under `models/` and run the [CPU build](../building.md#cpu) from the repository root.

- [`real-cugan-x2-conservative-f32.gguf`](https://huggingface.co/shiwano/real-cugan-gguf/resolve/main/real-cugan-x2-conservative-f32.gguf)
- [`real-cugan-x4-conservative-f32.gguf`](https://huggingface.co/shiwano/real-cugan-gguf/resolve/main/real-cugan-x4-conservative-f32.gguf)

```sh
build/cpu/imaging-cli -m models/real-cugan-x2-conservative-f32.gguf -i input.png -o output/cugan2
build/cpu/imaging-cli -m models/real-cugan-x4-conservative-f32.gguf -i input.png -o output/cugan4
```

## Output

`image.upscale` returns an RGB8 `image` saved as `image.png`. The checkpoint fixes the scale at 2× or 4× per axis. Odd dimensions receive reflection padding and are cropped after upscaling. A single-pixel axis repeats its only pixel.

Axes over 256 px are tiled. Four passes compute the global SEBlock means before the output pass. The full output stays in host memory.

## Convert weights

Extract [updated_weights.zip](https://github.com/bilibili/ailab/releases/download/Real-CUGAN/updated_weights.zip) in the repository root. The converter identifies the original checkpoints by SHA-256.

```sh
python scripts/convert/real_cugan.py updated_weights/up2x-latest-conservative.pth models/real-cugan-x2-conservative-f32.gguf
python scripts/convert/real_cugan.py updated_weights/up4x-latest-conservative.pth models/real-cugan-x4-conservative-f32.gguf
```

For F16, add `--f16` and use the suffix `-f16.gguf`.

## License

[MIT](../../licenses/Real-CUGAN.txt) · [Upstream model license discussion](https://github.com/bilibili/ailab/issues/17#issuecomment-1029590725)
