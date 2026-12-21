# SAM ViT-B and SAM 2.1 Hiera Tiny

Segment a subject with points, a bounding box, or both. Adjust the example coordinates to your image.

## Quick start

Save [`sam-vit-base-f16.gguf`](https://huggingface.co/shiwano/sam-gguf/resolve/main/sam-vit-base-f16.gguf) or [`sam2.1-hiera-tiny-f16.gguf`](https://huggingface.co/shiwano/sam-gguf/resolve/main/sam2.1-hiera-tiny-f16.gguf) under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

```sh
build/cpu/imaging-cli -m models/sam2.1-hiera-tiny-f16.gguf -i input.png -o output/sam2 --point 128,96
# ViT-B
build/cpu/imaging-cli -m models/sam-vit-base-f16.gguf -i input.png -o output/sam --point 128,96 --negative-point 0,0 --box 32,16,192,160
```

| Field             | Value                               |
| ----------------- | ----------------------------------- |
| Task              | `image.segment`                     |
| GGUF architecture | `sam-vit-base`, `sam2.1-hiera-tiny` |
| Weights           | Apache-2.0                          |

## Prompts

Coordinates are integers in the original image, with (0, 0) at the top left. Supply at least one point or one box.

| CLI                    | C API                                              |
| ---------------------- | -------------------------------------------------- |
| `--point X,Y`          | `imaging_request_add_point(request, x, y, 1)`      |
| `--negative-point X,Y` | `imaging_request_add_point(request, x, y, 0)`      |
| `--box X0,Y0,X1,Y1`    | `imaging_request_set_box(request, x0, y0, x1, y1)` |

Repeat the point options for up to 256 points total. A single box covers [x0, x1) × [y0, y1). The right and bottom coordinates can equal the image width and height.

## Output

ViT-B scales the long side to 1024 px. SAM 2.1 resizes to 1024 × 1024 and uses the dedicated single-mask token (`multimask_output=False`, `apply_postprocessing=False`). Both return a single `mask.png` at the original resolution (GRAY8, foreground 255, background 0).
Pass it to [LaMa](lama.md) to fill the selected region.

## Convert weights

### SAM 2.1 Hiera Tiny

Save [sam2.1_hiera_tiny.pt](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) under `models/`.

```sh
echo "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69  models/sam2.1_hiera_tiny.pt" | sha256sum -c -
python scripts/convert/sam2.py models/sam2.1_hiera_tiny.pt models/sam2.1-hiera-tiny-f16.gguf --f16
```

### ViT-B

Save [model.safetensors](https://huggingface.co/facebook/sam-vit-base/tree/70c1a07f894ebb5b307fd9eaaee97b9dfc16068f) under `models/sam-vit-base/`.

```sh
echo "892c410e496344e527255ccdcb2cb7244a609acb5389c7c4fdba1288f861c579  models/sam-vit-base/model.safetensors" | sha256sum -c -
python scripts/convert/sam.py "models/sam-vit-base/model.safetensors" "models/sam-vit-base-f32.gguf"
```

[Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
