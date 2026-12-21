# Depth Anything V2 Small

Estimate relative inverse depth. Larger values indicate closer objects.

## Quick start

Save [`depth-anything-v2-vits-f16.gguf`](https://huggingface.co/shiwano/depth-anything-gguf/resolve/main/depth-anything-v2-vits-f16.gguf) under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

```sh
build/cpu/imaging-cli -m models/depth-anything-v2-vits-f16.gguf -i input.png -o output/depth_anything2
```

Open `output/depth_anything2/depth.png` for a preview. Use a new output directory for each run. The CLI refuses to overwrite existing results.

| Field             | Value                    |
| ----------------- | ------------------------ |
| Task              | `image.estimate`         |
| GGUF architecture | `depth-anything-v2-vits` |
| Weights           | Apache-2.0               |

## Options

`--input-size N` sets the short side in pixels (default 518, multiples of 14 from 14 to 896). If a wide or tall image exceeds the 4,096-patch limit, the CLI reports `unsupported token grid`. Reduce `--input-size` and try again. For an 800 × 200 image, use `--input-size 392`.

C API key for `imaging_request_set_int` is `input_size`.

## Output

- `depth.npy` stores an H × W × 1 float32 map at the input resolution.
- `depth.png` is a grayscale preview.

The C API reports `IMAGING_DEPTH_RELATIVE_INVERSE`. For metric depth, use [MoGe](moge.md).

## Convert weights

Create a `models/` directory and save [the Small checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/tree/03876f8651c73a60fe4c2c48294e09fcb6838fcf) as `models/depth_anything_v2_vits.pth`. The converter also accepts safetensors with the original tensor names.

```sh
echo "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378  models/depth_anything_v2_vits.pth" | sha256sum -c -
python scripts/convert/depth_anything2.py "models/depth_anything_v2_vits.pth" "models/depth-anything-v2-vits-f32.gguf"
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
