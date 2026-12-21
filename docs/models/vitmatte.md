# ViTMatte-S

Extract a selected subject with a trimap or a binary mask from [SAM ViT-B](sam.md) or [SAM 2.1 Hiera Tiny](sam2_1.md).

## Quick start

Save [vitmatte-small-composition-1k-f16.gguf](https://huggingface.co/shiwano/vitmatte-gguf/resolve/main/vitmatte-small-composition-1k-f16.gguf) under `models/`. For the binary mask example, also download [sam-vit-base-f16.gguf](https://huggingface.co/shiwano/sam-gguf/resolve/main/sam-vit-base-f16.gguf) and adjust the box to the subject.

```sh
build/cpu/imaging-cli -m models/sam-vit-base-f16.gguf -i input.png --box 32,16,192,160 -o output/sam
build/cpu/imaging-cli -m models/vitmatte-small-composition-1k-f16.gguf -i input.png --mask output/sam/mask.png --trimap-radius 16 -o output/cutout
```

For an existing trimap, omit `--trimap-radius`.

```sh
build/cpu/imaging-cli -m models/vitmatte-small-composition-1k-f16.gguf -i input.png --mask trimap.png -o output/matte
```

| Field             | Value                           |
| ----------------- | ------------------------------- |
| Task              | `image.matte`                   |
| GGUF architecture | `vitmatte-small-composition-1k` |
| Weights           | Apache-2.0                      |

## Inputs

Supply a grayscale PNG matching the original image dimensions. A trimap uses 0 for background, 128 for unknown and 255 for foreground. Only unknown pixels receive predicted alpha.

| CLI                 | C API                                                  |
| ------------------- | ------------------------------------------------------ |
| `--mask FILE`       | `imaging_request_set_mask(request, &gray8)`            |
| `--trimap-radius N` | `imaging_request_set_int(request, "trimap_radius", N)` |
| `--input-size N`    | `imaging_request_set_int(request, "input_size", N)`    |

With a radius of 1–16384 original pixels, the mask must contain only 0 and 255. Each square neighborhood extends N pixels in each direction, clipped to the image. All-white neighborhoods become foreground, all-black neighborhoods become background, and mixed neighborhoods become unknown. Increase the radius if the mask misses fine hair. A wide band may include nearby subjects.

The model resizes RGB with bilinear interpolation and the trimap with nearest-neighbor sampling to 1024 × 1024 by default. Use 512 for a smaller workspace.

## Output

`image.png` (`image`, RGBA8) preserves the original RGB. `mask.png` (`mask`, GRAY8) contains the same alpha. Both match the original dimensions. Known pixels retain their original trimap values after resizing alpha.

## Convert weights

Download [model.safetensors](https://huggingface.co/hustvl/vitmatte-small-composition-1k/tree/6a58ad7646403c1df626fbd746900aec7361ea1d) into `models/vitmatte-small-composition-1k/`.

```sh
echo "bda9289db1bb6762d978b42d1c62ae3f34daf7497171a347a1d09657efd788cb  models/vitmatte-small-composition-1k/model.safetensors" | sha256sum -c -
python scripts/convert/vitmatte.py models/vitmatte-small-composition-1k/model.safetensors models/vitmatte-small-composition-1k-f16.gguf --f16
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
