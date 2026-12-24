# SAM 3 and SAM 3.1

Segment instances of one concept in a still image. Save [sam3-f16.gguf](https://huggingface.co/shiwano/sam3-gguf/resolve/main/sam3-f16.gguf) under `models/` for SAM 3. For SAM 3.1, use [sam3.1-f16.gguf](https://huggingface.co/shiwano/sam3-gguf/resolve/main/sam3.1-f16.gguf) with the same options. Both GGUFs contain only the still-image detector and tokenizer.

```sh
build/cpu/imaging-cli -m models/sam3-f16.gguf -i input.jpg --text "chair" -o output/sam3
```

| Field             | Value                                                                                 |
| ----------------- | ------------------------------------------------------------------------------------- |
| Task              | `image.segment`                                                                       |
| GGUF architecture | `sam3`                                                                                |
| Weights           | [SAM License](../../licenses/SAM3.txt), including use and redistribution restrictions |

Supply a nonblank UTF-8 noun phrase without NUL. The tokenizer is embedded in the GGUF. Point and box prompts are unsupported. For the C API, call `imaging_request_set_text(request, "chair", 5)` on the image request.

`imaging_request_set_text` accepts up to 512 bytes. The model's 32 positions include the start and end tokens, leaving 30 CLIP tokens for the prompt. Longer prompts cause `imaging_session_run` to return `IMAGING_ERR_INVALID_ARGUMENT` with a null result. The CLI exits with an error. Neither interface truncates the prompt.

A session reuses the last image embedding across text prompts and score thresholds. Changing the image dimensions or RGB values replaces the cache. Alpha and row padding are ignored. `imaging_trim_pools` clears the cache. Session workspace includes the 20.25 MiB F32 embedding. The session also keeps a host RGB8 copy (3 bytes per pixel).

## Output

`--score-threshold S` or `imaging_request_set_score_threshold` accepts a value in [0, 1] (default 0.5). The score is the product of the query and presence probabilities. The CLI writes:

- `detections.json` with up to 200 detections above the threshold, sorted by decreasing score with query order breaking ties. Each entry has `score`, `class_id` (0 for the supplied concept), and `box` ([x0, y0, x1, y1] in original pixels, top-left origin, exclusive upper bounds). An empty array means no match.
- `mask_0.png`, `mask_1.png`, … in detection order. Each mask is GRAY8 at the original resolution, with 255 for foreground and 0 for background. Masks may overlap.

Use `imaging_result_get_detections(result, "detections", &data, &count)`. For each zero-based detection index `i`, pass `imaging_result_name(result, i + 1)` to `imaging_result_get_image`. Names, detections and mask buffers remain valid until `imaging_result_free`. With no matches the result has one output, `detections`, with a null data pointer and zero count.

## Video tracking

Download [sam3.1-video-f16.gguf](https://huggingface.co/shiwano/sam3-gguf/resolve/main/sam3.1-video-f16.gguf). Architecture `sam3.1-video` supports both `image.segment` and whole-video `video.segment`. Use FFmpeg and ffprobe on PATH.

```sh
build/cuda/imaging-cli --backend cuda -m models/sam3.1-video-f16.gguf -i input.mp4 --track --text "car" -o output/cars
```

`--score-threshold S` or `imaging_request_set_score_threshold` sets the minimum grounding score (0–1, default 0.4). Only detections with scores above the threshold reach the tracker. New tracks also require a score of at least 0.65.

`tracks.json` contains one entry per decoded frame in presentation order, including frames with an empty `tracks` array. Each track has `track_id`, the initial detection `score` and a `mask` filename (`mask-FRAME-ID.png`). Indices start at zero. Masks are original-size GRAY8 with values 0 and 255.

The tracker confirms a track after three consecutive matches, with two frames of lookahead. When a propagated mask covers multiple high-confidence detections and only one overlaps the previous mask by at least 0.5 IoM, that detection replaces the merged mask. It uses 16 slots per bucket, up to 32 active objects, and reconditions every 16 frames. An established track expires after 16 consecutive unmatched frames. A new run resets IDs and memory. The CLI holds the decoded RGB8 video and one indexed GRAY8 mask per frame with visible tracks in host memory. It expands one binary mask at a time for PNG output.

`--grounding-batch N` groups 1–16 frames before propagation (default 1). Grounding graphs run sequentially. `--history N` retains up to N pointer frames and min(N, 7) spatial frames (default 16), including up to four recent conditioning frames. The corresponding `imaging_request_set_int` keys are `grounding_batch`, `pointer_history` and `memory_history`. The shorter pointer history also limits spatial history.

## Convert weights

Save `model.safetensors` and `tokenizer.json` from [facebook/sam3](https://huggingface.co/facebook/sam3/tree/3c879f39826c281e95690f02c7821c4de09afae7) in `models/sam3/`. For [facebook/sam3.1](https://huggingface.co/facebook/sam3.1/tree/daa63191845a41281374e725f4c9e51c7a824460), save `sam3.1_multiplex.pt` and its `tokenizer.json` in `models/sam3.1/`. Both checkpoints require access approval.

```sh
python scripts/convert/sam3.py models/sam3/model.safetensors models/sam3-f16.gguf --f16
python scripts/convert/sam3.py models/sam3.1/sam3.1_multiplex.pt models/sam3.1-f16.gguf --f16
python scripts/convert/sam3.py models/sam3.1/sam3.1_multiplex.pt models/sam3.1-video-f16.gguf --video --f16
```

Omit `--f16` for F32. Redistribution requires the [SAM License](../../licenses/SAM3.txt) and a copy of its terms.
