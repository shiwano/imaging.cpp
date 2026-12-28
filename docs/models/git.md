# GIT-base

Generate one English caption per image or video. The CLI selects the task from the GGUF architecture.

## Quick start

Save [git-base-coco-f16.gguf](https://huggingface.co/shiwano/git-gguf/resolve/main/git-base-coco-f16.gguf) for images or [git-base-vatex-f16.gguf](https://huggingface.co/shiwano/git-gguf/resolve/main/git-base-vatex-f16.gguf) for videos under `models/`. Video input requires FFmpeg and ffprobe.

```sh
build/cpu/imaging-cli -m models/git-base-coco-f16.gguf -i input.jpg -o output/photo
build/cpu/imaging-cli -m models/git-base-vatex-f16.gguf -i clip.mp4 -o output/clip
cat output/photo/caption.txt output/clip/caption.txt
```

## Input and output

COCO uses a bicubic resize and CLIP normalization. VATEX samples the middle frame of each of six equal intervals by frame index, repeating frames for shorter clips. It uses bilinear resize and maps RGB values to [-1, 1]. Both resize the short edge to 224 pixels and center-crop to 224 × 224.

Greedy decoding starts with `[CLS]` and stops at `[SEP]` or 32 generated tokens. The GGUF includes the WordPiece vocabulary. The [C API](../api.md) returns `caption` as UTF-8. The CLI writes it to `caption.txt` with a trailing newline. Captions can omit actions or misidentify objects. Trim long videos to caption individual shots.

## Convert weights

Use Python with PyTorch and NumPy. Download `pytorch_model.bin` and `vocab.txt` from [COCO](https://huggingface.co/microsoft/git-base-coco/tree/a13141da42abd4a8cbf283601a8104265f537cee) and [VATEX](https://huggingface.co/microsoft/git-base-vatex/tree/623363cef8744c57438ce8d62b30bef1fbbec111) into the corresponding directories.

```sh
python scripts/convert/git.py git-base-coco git-base-coco-f16.gguf --variant coco --f16
python scripts/convert/git.py git-base-vatex git-base-vatex-f16.gguf --variant vatex --f16
```

For F32, omit `--f16` and choose a new output path. Both checkpoints use the [MIT License](../../licenses/GIT.txt).
