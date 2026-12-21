# big-lama

Fill a masked region. This example uses the mask from the [SAM ViT-B quick start](sam.md#quick-start) on the same input image.

## Quick start

Save [`big-lama-f16.gguf`](https://huggingface.co/shiwano/lama-gguf/resolve/main/big-lama-f16.gguf) under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

```sh
build/cpu/imaging-cli -m models/big-lama-f16.gguf -i input.png -o output/lama --mask output/sam/mask.png
```

| Field             | Value           |
| ----------------- | --------------- |
| Task              | `image.inpaint` |
| GGUF architecture | `big-lama`      |
| Weights           | Apache-2.0      |

## Mask

`--mask FILE` takes a grayscale image with the same dimensions as the input. Every nonzero pixel selects a location to fill.
In the C API, pass an `IMAGING_GRAY8` image to `imaging_request_set_mask(request, &mask)` and keep its buffer alive through the run.

## Mask crop

By default LaMa processes the full image. Use `--crop-padding 64` or `imaging_request_set_int(request, "crop_padding", 64)` to add 64 input pixels on each side of the bounding box of all nonzero mask pixels. Padding accepts 1–16384 px. Set it to 0 to restore full-image inference.

Disconnected regions share one crop. The crop stops at the image edges. An empty mask returns the original RGB pixels. A crop covering the whole image uses full-image inference.

## Output

The internal long side of the full image or crop is capped at 512 px. The output `image.png` is RGB8 at the original resolution.
Pixels where the mask is zero retain the original RGB values.

## Convert weights

Save [big-lama.zip](https://huggingface.co/smartywu/big-lama/tree/05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9) under `models/`. Extract the checkpoint with `unzip`.

```sh
echo "f1b358ca24093b93a106183b98a3dea6e8ed09f3b43ea7251eb2c81e7b4575f6  models/big-lama.zip" | sha256sum -c -
unzip -n "models/big-lama.zip" big-lama/models/best.ckpt -d models
python scripts/convert/lama.py "models/big-lama/models/best.ckpt" "models/big-lama-f32.gguf"
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
