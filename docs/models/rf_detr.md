# RF-DETR Nano

[RF-DETR Nano](https://github.com/roboflow/rf-detr) detects COCO objects in an RGB image. The model resizes the full image to 384 × 384 with bilinear interpolation and applies ImageNet normalization.

## Quick start

Save [rf-detr-nano-f16.gguf](https://huggingface.co/shiwano/rf-detr-gguf/resolve/main/rf-detr-nano-f16.gguf) under `models/`.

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
