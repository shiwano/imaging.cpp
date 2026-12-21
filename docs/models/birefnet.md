# BiRefNet

Remove the background with BiRefNet_lite (Swin-T), BiRefNet (Swin-L) or BiRefNet-matting (Swin-L).

## Quick start

Save the GGUF for your variant under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

- [`birefnet-lite-f16.gguf`](https://huggingface.co/shiwano/birefnet-gguf/resolve/main/birefnet-lite-f16.gguf)
- [`birefnet-f16.gguf`](https://huggingface.co/shiwano/birefnet-gguf/resolve/main/birefnet-f16.gguf)
- [`birefnet-matting-f16.gguf`](https://huggingface.co/shiwano/birefnet-gguf/resolve/main/birefnet-matting-f16.gguf)

```sh
build/cpu/imaging-cli -m models/birefnet-lite-f16.gguf -i input.png -o output/birefnet
build/cpu/imaging-cli -m models/birefnet-f16.gguf -i input.png -o output/birefnet-standard
build/cpu/imaging-cli -m models/birefnet-matting-f16.gguf -i input.png -o output/birefnet-matting
```

| Field             | Value                                           |
| ----------------- | ----------------------------------------------- |
| Task              | `image.matte`                                   |
| GGUF architecture | `birefnet-lite`, `birefnet`, `birefnet-matting` |
| Weights           | MIT                                             |

## Options

All variants use a square internal resolution of 1024 by default.
Set `--input-size 512` or use `imaging_request_set_int(request, "input_size", 512)` to reduce workspace. At 512, some subjects can disappear entirely.

## Output

- `image.png` retains the input RGB and adds the predicted alpha channel (RGBA8).
- `mask.png` stores the same alpha channel (GRAY8).

Both images match the input resolution. For foreground color refinement, use [BEN2](ben2.md).

## Convert weights

Save each `model.safetensors` under its matching directory, [models/BiRefNet_lite/](https://huggingface.co/ZhengPeng7/BiRefNet_lite/tree/2ae66b9b0d60c56f52edeb37328a1fa5e425bfcc) or [models/BiRefNet/](https://huggingface.co/ZhengPeng7/BiRefNet/tree/ee8863f3d5a45cee9a24359528309b5b8b8ced06). Run the checksum and conversion lines for the variants you downloaded.

```sh
echo "4417d89795250e698c3cb0ae8df15743810065f646f48a694fdfa7ca052d0815  models/BiRefNet_lite/model.safetensors" | sha256sum -c -
echo "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154  models/BiRefNet/model.safetensors" | sha256sum -c -
python scripts/convert/birefnet.py "models/BiRefNet_lite/model.safetensors" "models/birefnet-lite-f32.gguf"
python scripts/convert/birefnet.py "models/BiRefNet/model.safetensors" "models/birefnet-f32.gguf"
```

For [BiRefNet-matting](https://huggingface.co/ZhengPeng7/BiRefNet-matting/tree/8f8a4ff740900da6d8115ebff754bb4daae2e4cd), pass `--matting`. Standard and Matting share the same tensor names and shapes. Matting rounds alpha to the nearest byte before resizing.

```sh
echo "a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb  models/BiRefNet-matting/model.safetensors" | sha256sum -c -
python scripts/convert/birefnet.py models/BiRefNet-matting/model.safetensors models/birefnet-matting-f16.gguf --matting --f16
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
