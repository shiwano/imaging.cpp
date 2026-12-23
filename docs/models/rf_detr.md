# RF-DETR Nano

[RF-DETR Nano](https://github.com/roboflow/rf-detr) detects COCO objects in an RGB image. The model resizes the full image to 384 × 384 with bilinear interpolation and applies ImageNet normalization.

## Quick start

Save [rf-detr-nano-f16.gguf](https://huggingface.co/shiwano/rf-detr-gguf/resolve/main/rf-detr-nano-f16.gguf) or [rf-detr-nano-f32.gguf](https://huggingface.co/shiwano/rf-detr-gguf/resolve/main/rf-detr-nano-f32.gguf) under `models/`. Both files support detection and tracking.

```sh
build/cpu/imaging-cli -m models/rf-detr-nano-f16.gguf -i input.jpg -o output/detect --score-threshold 0.5
```

## Output

`image.detect` returns `detections`. The CLI writes a JSON array to `detections.json`. An empty array means no detections.

```json
[{ "box": [548, 421, 661, 595], "class_id": 62, "score": 0.7675875 }]
```

- `box` is `[x0, y0, x1, y1]` in original image pixels, measured from the top left. Left and top round down. Right and bottom round up and are exclusive. Boxes are clipped to the image. Empty boxes are discarded.
- `class_id` indexes [Roboflow's COCO label map](https://huggingface.co/Roboflow/rf-detr-nano/blob/9f201577d9415f0378084748d27e68586e6b3600/config.json).
- `score` is the sigmoid probability. The model selects the top 300 query/class pairs and keeps scores strictly above `--score-threshold` (0–1, default 0.5), in descending order. No NMS is applied.

## Video tracking

Use [ByteTrack](https://github.com/FoundationVision/ByteTrack) with the same GGUF. Install ffmpeg and ffprobe on PATH.

```sh
build/cpu/imaging-cli -m models/rf-detr-nano-f32.gguf -i input.mp4 --track -o output/track
```

`tracks.json` contains one entry per decoded frame in presentation order. Frame indices start at zero. Boxes are Kalman-filtered floating-point pixel coordinates in the same order as detections and may extend beyond the image. Scores come from the current detection.

```json
[
  {
    "frame": 0,
    "tracks": [{ "track_id": 1, "class_id": 1, "score": 0.91, "box": [12, 20, 64, 108] }]
  },
  { "frame": 1, "tracks": [] }
]
```

The [C API](../api.md#tracking) accepts `imaging_session_set_track_params(session, score_threshold, max_lost_frames)` before each video. It resets IDs and tracks. `imaging_session_reset_tracks` preserves both settings. The CLI uses the defaults of 0.5 for `score_threshold` (0.1–0.9 inclusive) and 30 for `max_lost_frames` (nonnegative, independent of FPS).

- Match within each `class_id`. First match active and lost tracks at `score > score_threshold` using cost `1 - IoU × score` up to 0.8. Match remaining active tracks at `0.1 < score < score_threshold` using IoU ≥ 0.5.
- Confirm tentative tracks on the next frame with an unmatched high-score detection at cost ≤ 0.7. Discard unconfirmed tracks after a miss. Remaining detections with `score >= score_threshold + 0.1` start tracks. Only the first frame confirms new tracks immediately.
- Emit confirmed matches only. Keep lost tracks through `max_lost_frames` consecutive misses and discard them on the next miss. IDs start at 1 across all classes and are never reused within a video. Each CLI run or [C API reset](../api.md#tracking) starts a new sequence.

## SAM masks

Pass each box unchanged to [SAM ViT-B](sam.md) or [SAM 2.1 Hiera Tiny](sam2_1.md) on the same image. This example uses one SAM run per detection.

```sh
i=0
jq -r '.[].box | join(",")' output/detect/detections.json |
while read -r box; do
    i=$((i + 1))
    build/cpu/imaging-cli -m models/sam-vit-base-f16.gguf -i input.jpg -o "output/object-$i" --box "$box"
done
```

With the [C API](../api.md#results), keep the detection result alive while reading the array. Reuse the SAM session and `image.segment` request for each box.

```c
const imaging_detection *items;
size_t count;
if (imaging_result_get_detections(result, "detections", &items, &count) == IMAGING_OK) {
    for (size_t i = 0; i < count; ++i) {
        const imaging_detection *d = &items[i];
        if (imaging_request_set_box(segment, d->x0, d->y0, d->x1, d->y1) != IMAGING_OK) break;
        imaging_result *object = NULL;
        if (imaging_session_run(sam, segment, &object) != IMAGING_OK) break;
        imaging_image mask;
        if (imaging_result_get_image(object, "mask", &mask) == IMAGING_OK)
            save_mask(i, &mask);
        imaging_result_free(object);
    }
}
```

## Convert weights

Save [model.safetensors](https://huggingface.co/Roboflow/rf-detr-nano/resolve/9f201577d9415f0378084748d27e68586e6b3600/model.safetensors) under `models/`. The [weights](https://huggingface.co/Roboflow/rf-detr-nano) are licensed under Apache-2.0.

```sh
python scripts/convert/rf_detr.py models/model.safetensors models/rf-detr-nano-f16.gguf --f16
python scripts/convert/rf_detr.py models/model.safetensors models/rf-detr-nano-f32.gguf
```
