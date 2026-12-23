# SAM 2.1 Hiera Tiny

Segment a subject with points, a bounding box, or both. Adjust the example coordinates to your image.

## Quick start

Save [`sam2.1-hiera-tiny-f16.gguf`](https://huggingface.co/shiwano/sam2-gguf/resolve/main/sam2.1-hiera-tiny-f16.gguf) under `models/`. Run from the repository root with the [CPU build](../building.md#cpu).

```sh
build/cpu/imaging-cli -m models/sam2.1-hiera-tiny-f16.gguf -i input.png -o output/sam2 --point 128,96
```

| Field             | Value               |
| ----------------- | ------------------- |
| Task              | `image.segment`     |
| GGUF architecture | `sam2.1-hiera-tiny` |
| Weights           | Apache-2.0          |

## Prompts

Coordinates are integers in the original image, with (0, 0) at the top left. Supply at least one point or one box.

| CLI                    | C API                                              |
| ---------------------- | -------------------------------------------------- |
| `--point X,Y`          | `imaging_request_add_point(request, x, y, 1)`      |
| `--negative-point X,Y` | `imaging_request_add_point(request, x, y, 0)`      |
| `--box X0,Y0,X1,Y1`    | `imaging_request_set_box(request, x0, y0, x1, y1)` |

Repeat the point options for up to 256 points total. A single box covers [x0, x1) × [y0, y1). The right and bottom coordinates can equal the image width and height.

## Output

SAM 2.1 resizes to 1024 × 1024 and uses the dedicated single-mask token (`multimask_output=False`, `apply_postprocessing=False`). The CLI saves a single `mask.png` at the original resolution (GRAY8, foreground 255, background 0).
Pass it to [LaMa](lama.md) to fill the selected region.

## Video tracking

Save [`sam2.1-hiera-tiny-video-f16.gguf`](https://huggingface.co/shiwano/sam2-gguf/resolve/main/sam2.1-hiera-tiny-video-f16.gguf) under `models/`. This GGUF supports both `video.segment` and `image.segment`. The original GGUF supports only `image.segment`.

With ffmpeg and ffprobe on PATH, track one subject forward in the [SAM 2 bedroom demo](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/notebooks/videos/bedroom.mp4).

```sh
build/cuda/imaging-cli -m models/sam2.1-hiera-tiny-video-f16.gguf -i bedroom.mp4 -o output/track --backend cuda --track --point 230,250 --rebox 120,0,164,174,412
```

Supply points or a box on frame 0. Each optional `--rebox INDEX,X0,Y0,X1,Y1` restarts tracking at that frame. Use increasing positive indices in decode order. The CLI writes original-size GRAY8 masks as `mask-0.png`, `mask-1.png`, … (foreground 255, background 0). Frames classified as absent have empty masks.

Tracking selects the highest predicted IoU among three candidates for a single point or an unprompted frame. A box or multiple points use the single-mask token. The session keeps the latest prompted frame, up to six subsequent spatial memories and up to fifteen subsequent object pointers.

## Convert weights

Save [sam2.1_hiera_tiny.pt](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) under `models/`.

```sh
echo "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69  models/sam2.1_hiera_tiny.pt" | sha256sum -c -
python scripts/convert/sam2.py models/sam2.1_hiera_tiny.pt models/sam2.1-hiera-tiny-f16.gguf --f16
python scripts/convert/sam2.py models/sam2.1_hiera_tiny.pt models/sam2.1-hiera-tiny-video-f16.gguf --video --f16
```

[SAM ViT-B](sam.md) · [Conversion options](../cli.md#convert-weights) · [C API](../api.md) · [All models](../../README.md#supported-models)
