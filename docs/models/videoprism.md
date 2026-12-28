# VideoPrism-LvT-B

Encode a video clip and a text query as unit vectors for cosine similarity.

## Quick start

Save [videoprism-lvt-base-f16.gguf](https://huggingface.co/shiwano/videoprism-gguf/resolve/main/videoprism-lvt-base-f16.gguf) under `models/`. Install FFmpeg and ffprobe for video input. Run from the repository root with the [CPU build](../building.md#cpu).

```sh
model=models/videoprism-lvt-base-f16.gguf
build/cpu/imaging-cli -m "$model" -i clip.mp4 -o output/clip
build/cpu/imaging-cli -m "$model" --text "A man drumming on bottles" -o output/query
```

Each command writes a normalized float32 vector of shape `(768,)` to `embedding.npy`. Rank clips by descending dot product with the query. Use the same checkpoint for clips and queries. For shot search, encode each [shot](transnetv2.md) separately.

| Field             | Value                        |
| ----------------- | ---------------------------- |
| Tasks             | `video.embed`, `text.embed`  |
| GGUF architecture | `videoprism-lvt-base`        |
| Weights           | Apache-2.0                   |

## Input and output

`video.embed` takes one or more equally sized RGB8 frames in presentation order. From N frames, it samples zero-based indices `floor((2i + 1) N / 32)` for i = 0…15, repeating frames for short clips. Sampling uses frame indices regardless of PTS or chunk boundaries. Each frame is resized to 288 × 288 with bilinear filtering and scaled to [0, 1]. The CLI counts frames with ffprobe before decoding and retains at most 16 selected frames.

`text.embed` replaces ASCII punctuation with spaces, lowercases text, collapses whitespace and appends a period. It takes the first 64 c4_en SentencePiece tokens. Both encoders and the tokenizer are in the GGUF.

Read either result with `imaging_result_get_vector(result, "embedding", &data, &count)`.

## Convert weights

Use the [Google checkpoint](https://huggingface.co/google/videoprism-lvt-base-f16r288/tree/0119cca7d1fe61aa1d5718e1f71605703e1562e7) and [c4_en tokenizer](https://huggingface.co/google/siglip-base-patch16-224/blob/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed/spiece.model). Install NumPy, PyTorch and sentencepiece 0.2.3.

```sh
python scripts/convert/videoprism.py flax_lvt_base_f16r288_repeated.npz spiece.model videoprism-lvt-base-f16.gguf --f16
```

[Upstream](https://github.com/google-deepmind/videoprism) · [C API](../api.md) · [All models](../../README.md#supported-models)
