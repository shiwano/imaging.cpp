# SEA-RAFT

[SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT/tree/9137517ba24e628442aec097d3afe71d03503b75) estimates forward optical flow. The Spring checkpoints use GGUF architectures `sea-raft-s` and `sea-raft-m`.

## Quick start

Save a GGUF under `models/`.

| Model | F32 (recommended) | F16 |
| --- | --- | --- |
| S | [sea-raft-s-f32.gguf](https://huggingface.co/shiwano/sea-raft-gguf/resolve/main/sea-raft-s-f32.gguf) | [sea-raft-s-f16.gguf](https://huggingface.co/shiwano/sea-raft-gguf/resolve/main/sea-raft-s-f16.gguf) |
| M | [sea-raft-m-f32.gguf](https://huggingface.co/shiwano/sea-raft-gguf/resolve/main/sea-raft-m-f32.gguf) | [sea-raft-m-f16.gguf](https://huggingface.co/shiwano/sea-raft-gguf/resolve/main/sea-raft-m-f16.gguf) |

Use two RGB images of equal size. S and M default to four updates. L uses M weights and twelve updates.

```sh
build/cpu/imaging-cli -m models/sea-raft-s-f32.gguf -i first.png --next second.png -o output/s
build/cpu/imaging-cli -m models/sea-raft-m-f32.gguf -i first.png --next second.png --iterations 12 -o output/l
```

The CLI writes `flow_x.npy` and `flow_y.npy` at input resolution. Values are float32 displacements in pixels from the first image to the second, positive right and down.

Use either model with `--flow-model` for [video inpainting](../cli.md#video-inpainting). The [C API](../api.md#inputs-and-tasks) accepts `iterations` on both `video.flow` and `video.inpaint`.

## Inference

Inference runs at input resolution. Edge replication pads both sides to a multiple of 8 with a minimum of 128 pixels per axis. The context encoder predicts the initial flow. Each update samples a 9 × 9 neighborhood at four correlation levels. Learned convex upsampling restores the input scale before cropping.

For padded dimensions 8W × 8H, the largest correlation tensor uses W × H × (W + 20) × (H + 20) F32 elements. Counts above 2³¹ − 1 are rejected. See [workspace measurements](../backends.md#videoflow).

## Conversion

Use Python with PyTorch, NumPy and safetensors. Save each checkpoint under its repository name.

- [Tartan-C-T-TSKH-spring540x960-S/model.safetensors](https://huggingface.co/MemorySlices/Tartan-C-T-TSKH-spring540x960-S/blob/31b9b4b711bd2d0d0d38cb99d93ba144beb2dc92/model.safetensors) at `31b9b4b711bd2d0d0d38cb99d93ba144beb2dc92`, SHA-256 `d6a75e47f2630ba6c354ce84a322e24c3d9def668a6956f340a054b9a3211908`
- [Tartan-C-T-TSKH-spring540x960-M/model.safetensors](https://huggingface.co/MemorySlices/Tartan-C-T-TSKH-spring540x960-M/blob/eb97ef34ba5d856c3fa2cdcd073150c057ac8b69/model.safetensors) at `eb97ef34ba5d856c3fa2cdcd073150c057ac8b69`, SHA-256 `cb8cfbf14c5e0f6734b64add383708b7ff68cc6089a0007c67165d4761346102`

Run from the imaging.cpp root. The converter folds BatchNorm into convolution weights and biases.

```sh
python scripts/convert/sea_raft.py Tartan-C-T-TSKH-spring540x960-S/model.safetensors sea-raft-s-f32.gguf
python scripts/convert/sea_raft.py Tartan-C-T-TSKH-spring540x960-S/model.safetensors sea-raft-s-f16.gguf --f16
python scripts/convert/sea_raft.py Tartan-C-T-TSKH-spring540x960-M/model.safetensors sea-raft-m-f32.gguf
python scripts/convert/sea_raft.py Tartan-C-T-TSKH-spring540x960-M/model.safetensors sea-raft-m-f16.gguf --f16
```
