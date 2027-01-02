# C API

Include [imaging.h](../include/imaging.h) and link the `imaging` CMake target. The library consumes decoded image buffers. The caller handles file I/O.

## Run a request

This example reads relative Z depth at the top-left pixel with [Depth Anything 3 Small](models/depth_anything3.md). It uses the default CPU session.

```c
#include "imaging.h"

imaging_status first_depth(const char *gguf, const imaging_image *image, float *value) {
    imaging_model *model = NULL;
    imaging_session *session = NULL;
    imaging_request *request = NULL;
    imaging_result *result = NULL;
    imaging_map depth;
    imaging_status status = imaging_model_load(gguf, &model);
    if (status != IMAGING_OK) goto done;
    status = imaging_session_create(model, NULL, &session);
    if (status != IMAGING_OK) goto done;
    status = imaging_request_create_for_task("image.estimate", image, &request);
    if (status != IMAGING_OK) goto done;
    status = imaging_session_run(session, request, &result);
    if (status != IMAGING_OK) goto done;
    status = imaging_result_get_map(result, "depth", &depth);
    if (status == IMAGING_OK) *value = depth.data[0];
done:
    imaging_result_free(result);
    imaging_request_free(request);
    imaging_session_free(session);
    imaging_model_free(model);
    return status;
}
```

For multiple images, load the model and create the session once. Keep the model alive until all its sessions are freed. Serialize runs on a given session.

## Configure a session

Create options with `imaging_options_create`, call `imaging_options_set(options, key, value)`, then pass the options to `imaging_session_create`. The session copies the options. Free them with `imaging_options_free`.

| Key            | Default | String values                                        |
| -------------- | ------- | ---------------------------------------------------- |
| `backend`      | `cpu`   | `cpu`, `cuda`, `rocm`, `vulkan`, `metal`             |
| `device`       | `0`     | Zero-based device index                              |
| `threads`      | `4`     | Positive CPU thread count up to `GGML_MAX_N_THREADS` |
| `cpu_fallback` | `false` | `true` or `false`                                    |

## Inputs and tasks

Set `imaging_image.data` to the first pixel. Both `size` and row `stride` are in bytes. Width and height must each be in the range 1–16384.
Use `IMAGING_RGB8`, `IMAGING_RGBA8` (alpha ignored), or `IMAGING_GRAY8` (replicated across RGB). Keep the image and any mask buffers alive until the run finishes.

For SAM 2.1 [`video.segment`](models/sam2_1.md#video-tracking), use `imaging_request_create_for_task("video.segment", &frame, &request)` once per decoded frame. Run requests in order on one session. Set points or a box on the first frame. Omit prompts to continue at the same dimensions. A new prompt replaces all tracking history and permits a size change. Read the original-size `IMAGING_GRAY8` mask with `imaging_result_get_image(result, "mask", &mask)`.

Failed or cancelled runs and `image.segment` leave tracking history unchanged. Use `imaging_session_reset_tracks(session)` after a seek or video change. Both reset and `imaging_trim_pools` discard SAM 2.1 tracking history. The next frame requires a prompt.

For [SAM 3.1 video](models/sam3.md#video-tracking), call `imaging_request_create_for_frames("video.segment", chunks, count, &request)`, then `imaging_request_set_text`. Supply one or more equally sized `IMAGING_FRAMES_RGB8` frames. The request copies the chunk descriptors. Keep the pixel buffers unchanged through the run. Each run starts a new video. Point and box prompts require SAM 2.1.

`imaging_result_get_tracks(result, "tracks", &data, &count)` returns an array of `imaging_mask_track` in ascending `frame_index`, then `track_id` order. Both indices start at zero. Each record has the initial detection `score` and an original-size `IMAGING_GRAY8` mask. Frames without visible tracks have no records. An empty result has one output named `tracks`, a null data pointer and zero count. The array and mask data remain valid until `imaging_result_free`. For `IMAGING_TRACKS`, output width is the record count, height and channels are 1.

By default, each track has a binary mask (0 or 255). With `imaging_request_set_int(request, "indexed_masks", 1)`, all records in a frame share one GRAY8 mask. Pixel value 0 is background. Values 1–32 select the corresponding record within that frame, starting at 1 in ascending `track_id` order. Use the record's `track_id` across frames. Set `indexed_masks` to 0 to restore binary masks.

For [MatAnyone2](models/matanyone2.md), call `imaging_request_create_for_frames("video.matte", chunks, count, &request)` with one RGB8 shot. Set the initial subject mask with `imaging_request_set_mask(request, &mask)`. Use an original-size `IMAGING_GRAY8` mask (background 0, subject 255). Keep both buffers unchanged through the run. Chunks share history within a request. Each run resets history. Read `alpha_0` through `alpha_<N-1>` with `imaging_result_get_map` for result-owned single-channel `IMAGING_F32_MAP` values in [0, 1] at input resolution.

For [FastDVDnet](models/fastdvdnet.md), pass one shot as `IMAGING_FRAMES_RGB8` to `imaging_request_create_for_frames("video.denoise", chunks, count, &request)`. Chunks form a continuous sequence. Set `imaging_request_set_int(request, "noise_sigma", 25)` to override the default 30 (5–55 in RGB8 units). Read `imaging_result_get_frames(result, "frames", &frames)` for the result-owned, tightly packed RGB8 sequence at the input dimensions and frame count.

For `video.inpaint`, create a session with [LaMa](models/lama.md#video-inpainting) or [FGT + LAFC](models/fgt.md). Call `imaging_session_set_flow_model(session, raft)` with a loaded RAFT Small or SEA-RAFT model. Both model handles must outlive the session. The flow session inherits the backend, device, thread count and fallback settings.

Pass one shot to `imaging_request_create_for_frames("video.inpaint", chunks, count, &request)` as `IMAGING_FRAMES_RGB8`. Supply `IMAGING_FRAMES_GRAY8` chunks with `imaging_request_set_masks(request, masks, mask_chunk_count)`. Nonzero pixels mark holes. Dimensions and total frame counts must match. Chunk boundaries and strides can differ. Keep both sets of buffers unchanged through the run. Read `imaging_result_get_frames(result, "frames", &frames)` for a result-owned, tightly packed RGB8 sequence of the same length and dimensions.

For `video.flow`, pass exactly two equally sized `IMAGING_FRAMES_RGB8` frames in one or two chunks to `imaging_request_create_for_frames`. Keep the buffers unchanged through the run. See input limits for [RAFT Small](models/raft.md#inference) and [SEA-RAFT](models/sea_raft.md#inference). Read `flow_x` and `flow_y` with `imaging_result_get_map`. Both are single-channel `IMAGING_F32_MAP` outputs at input resolution. Displacements from the first frame to the second are in pixels, positive right and down.

For `video.flow` and `video.inpaint`, SEA-RAFT defaults to 4 updates. Use `imaging_request_set_int(request, "iterations", 12)` with M for L. RAFT Small supports only 12 updates.

For `video.interpolate`, call `imaging_request_create_for_frames("video.interpolate", chunks, chunk_count, &request)` with exactly two equally sized `IMAGING_FRAMES_RGB8` frames in one or two chunks. Keep both buffers alive and unchanged through the run. Each side must be 1–16384 pixels. The area after rounding both dimensions up to multiples of 128 must fit in 2²⁴ pixels.

Set `row_stride >= 3 * width` and `frame_stride >= (height - 1) * row_stride + 3 * width`. Each chunk needs at least `(count - 1) * frame_stride + (height - 1) * row_stride + 3 * width` bytes. Read the midpoint with `imaging_result_get_image(result, "image", &image)`. Its format is `IMAGING_RGB8` and its dimensions match the input.

For [CoTracker3 offline](models/cotracker3.md), create a `video.track_points` request with `imaging_request_create_for_frames`. Keep the equally sized `IMAGING_FRAMES_RGB8` frames unchanged through the run. Add 1–256 first-frame points with `imaging_request_add_point(request, x, y, 1)`. Read `imaging_result_get_map(result, "point_tracks", &map)`. The `IMAGING_F32_MAP` has width = point count, height = frame count and three channels (x, y, visible). Index by `map.data + 3 * (frame * map.width + point)` in insertion order.

For [GIT-base](models/git.md), use `imaging_request_create_for_task("image.caption", &image, &request)` with COCO or `imaging_request_create_for_frames("video.caption", chunks, count, &request)` with VATEX. Supply one or more equally sized RGB8 frames in presentation order for video. Read `imaging_result_get_text(result, "caption", &data, &size)` into a `const char *` and a `size_t`. The result owns the NUL-terminated UTF-8 string. Both `size` and the `IMAGING_UTF8` output width count bytes excluding the terminator. Height and channels are 1.

For [VideoMAE](models/videomae.md), call `imaging_request_create_for_frames("video.classify", chunks, count, &request)` with one or more equally sized `IMAGING_FRAMES_RGB8` frames in presentation order. Keep the buffers unchanged through the run. Sampling starts at frame zero and continues across chunk boundaries. Read `imaging_result_get_vector(result, "class_probabilities", &data, &count)` for 400 float32 softmax probabilities indexed by class ID.

`imaging_model_class_label(model, class_id)` returns the model-owned UTF-8 label until `imaging_model_free`. It returns NULL for a null model, a model without class labels or an out-of-range ID.

For [VideoPrism-LvT-B](models/videoprism.md), call `imaging_request_create_for_frames("video.embed", chunks, count, &request)` with one or more equally sized `IMAGING_FRAMES_RGB8` frames in presentation order. Keep the buffers unchanged through the run. Read one unit vector per clip or text query with `imaging_result_get_vector(result, "embedding", &data, &count)`. Both tasks return 768 floats.

For [Depth Anything 3 Small video](models/depth_anything3.md#video-reconstruction), pass one shot to `imaging_request_create_for_frames("video.reconstruct", chunks, count, &request)`. Supply equally sized RGB8 frames in presentation order. Set `window` and `input_size` with `imaging_request_set_int`. Each run starts a new coordinate system. Results enumerate four outputs per frame in the order below. Use `imaging_result_get_map` for depth and points and `imaging_result_get_matrix` for both camera matrices.

For [Video Depth Anything](models/video_depth_anything.md), call `imaging_request_create_for_frames("video.estimate", chunks, count, &request)` with one or more equally sized `IMAGING_FRAMES_RGB8` frames in presentation order. Keep the buffers unchanged through the run. Set `input_size` with `imaging_request_set_int` if needed. For each zero-based frame index `i`, pass `imaging_result_name(result, i)` to `imaging_result_get_map`. Each map has one channel and remains valid until the result is freed. `imaging_result_depth_kind` returns `IMAGING_DEPTH_RELATIVE_INVERSE` for Small and `IMAGING_DEPTH_METRIC_Z` (meters) for Metric Small.

For `video.detect_shots`, call `imaging_request_create_for_frames("video.detect_shots", chunks, chunk_count, &request)` with a nonempty array of `imaging_frames`. Each chunk holds one or more 48 × 27 `IMAGING_FRAMES_RGB8` frames. The total frame count must fit in a positive `int`. The request copies the descriptors. Keep the pixel buffers alive and unchanged through each run.

Byte strides must satisfy `row_stride >= 144` and `frame_stride >= 26 * row_stride + 144`. The minimum buffer `size` is `(count - 1) * frame_stride + 26 * row_stride + 144`. Each request processes one complete video in chunk order. Read the result with `imaging_result_get_vector(result, "probabilities", &data, &count)` for one float32 probability in [0, 1] per frame.

For `text.embed`, call `imaging_request_create_for_text("text.embed", text, size, &request)`. The request copies `size` bytes of UTF-8. An empty string is valid.

Use `imaging_model_architecture` to identify the GGUF and `imaging_model_supports(model, task)` to check task support. See the model guides for request parameters.

| Task                  | Models                                                                                             | Result names                                          |
| --------------------- | -------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| `image.estimate`      | [MoGe-2](models/moge2.md), [MoGe-3](models/moge3.md)                                               | `depth`, `normal`, `points`, `mask`, `intrinsics`     |
| `image.estimate`      | [Depth Anything 3](models/depth_anything3.md)                                                      | `depth`, `confidence`, `points`, `intrinsics`         |
| `image.matte`         | [BEN2](models/ben2.md), [BiRefNet](models/birefnet.md), [ViTMatte](models/vitmatte.md)             | `image`, `mask`                                       |
| `image.segment`       | [SAM ViT-B](models/sam.md), [SAM 2.1 Hiera Tiny](models/sam2_1.md)                                 | `mask`                                                |
| `image.segment`       | [SAM 3 / 3.1](models/sam3.md)                                                                      | `detections`, `mask_0`, `mask_1`, …                   |
| `image.inpaint`       | [LaMa](models/lama.md)                                                                             | `image`                                               |
| `video.segment`       | [SAM 2.1 Hiera Tiny Video](models/sam2_1.md#video-tracking)                                        | `mask`                                                |
| `video.segment`       | [SAM 3.1 Video](models/sam3.md#video-tracking)                                                     | `tracks`                                              |
| `video.matte`         | [MatAnyone2](models/matanyone2.md)                                                                 | `alpha_0`, …, `alpha_<N-1>`                           |
| `video.denoise`       | [FastDVDnet](models/fastdvdnet.md)                                                                 | `frames`                                              |
| `video.inpaint`       | [LaMa](models/lama.md#video-inpainting) or [FGT + LAFC](models/fgt.md) with RAFT Small or SEA-RAFT | `frames`                                              |
| `video.flow`          | [RAFT Small](models/raft.md), [SEA-RAFT](models/sea_raft.md)                                       | `flow_x`, `flow_y`                                    |
| `video.interpolate`   | [RIFE 4.26](models/rife.md)                                                                        | `image`                                               |
| `video.track_points`  | [CoTracker3 offline](models/cotracker3.md)                                                         | `point_tracks`                                        |
| `image.caption`       | [GIT-base COCO](models/git.md)                                                                     | `caption`                                             |
| `video.caption`       | [GIT-base VATEX](models/git.md)                                                                    | `caption`                                             |
| `video.classify`      | [VideoMAE Base Kinetics-400](models/videomae.md)                                                   | `class_probabilities`                                 |
| `video.embed`         | [VideoPrism-LvT-B](models/videoprism.md)                                                           | `embedding`                                           |
| `video.reconstruct`   | [Depth Anything 3 Small video](models/depth_anything3.md#video-reconstruction)                     | `depth_i`, `points_i`, `intrinsics_i`, `extrinsics_i` |
| `video.estimate`      | [Video Depth Anything Small](models/video_depth_anything.md)                                       | `depth_0`, `depth_1`, …                               |
| `video.detect_shots`  | [TransNet V2](models/transnetv2.md)                                                                | `probabilities`                                       |
| `image.pose`          | [DWPose-L](models/dwpose.md), [RTMW-L](models/rtmw.md), [RTMPose-m](models/rtmpose.md)             | `poses`, `image`                                      |
| `image.landmark_face` | [MediaPipe Face Landmarker](models/face_landmarker.md)                                             | `landmarks`, `blendshapes` or no outputs              |
| `image.detect_face`   | [YuNet](models/yunet.md)                                                                           | `faces`                                               |
| `image.detect`        | [RF-DETR Nano](models/rf_detr.md)                                                                  | `detections`                                          |
| `image.lineart`       | [Anyline](models/anyline.md)                                                                       | `image` (GRAY8, white lines on black)                 |
| `image.denoise`       | [NAFNet SIDD](models/nafnet.md)                                                                    | `image`                                               |
| `image.quality`       | [TOPIQ-NR](models/topiq.md)                                                                        | `score` (one float32 value)                           |
| `image.dejpeg`        | [SwinIR](models/swinir.md)                                                                         | `image` (RGB8, input dimensions)                      |
| `image.colorize`      | [DDColor Tiny](models/ddcolor.md)                                                                  | `image` (RGB8, input dimensions)                      |
| `image.deblur`        | [NAFNet GoPro](models/nafnet.md)                                                                   | `image`                                               |
| `image.upscale`       | [Real-ESRGAN](models/realesrgan.md), [Real-CUGAN](models/real_cugan.md)                            | `image` (RGB8, 2× or 4× per axis)                     |
| `image.embed`         | [DINOv2 Small](models/dinov2.md), [SigLIP 2](models/siglip2.md)                                    | `embedding`                                           |
| `text.embed`          | [SigLIP 2](models/siglip2.md), [VideoPrism-LvT-B](models/videoprism.md)                            | `embedding`                                           |

For SAM 3 and 3.1, call `imaging_request_set_text(request, text, size)` with the prompt byte count. The request copies the prompt. See [instance masks](models/sam3.md#output).

For `image.quality`, call `imaging_result_get_vector(result, "score", &data, &count)`. The output is an `IMAGING_F32_VECTOR` with width, height, channels and count all equal to 1. Higher scores indicate better predicted quality.

For `image.detect` and SAM 3 / 3.1, set the minimum score with `imaging_request_set_score_threshold(request, threshold)`. The threshold must be finite and in [0, 1]. Scores must exceed the threshold. The default is 0.4 for [SAM 3.1 video](models/sam3.md#video-tracking) and 0.5 for images. See [box coordinates and SAM prompts](models/rf_detr.md#output).

For LaMa, pass a matching `IMAGING_GRAY8` mask to `imaging_request_set_mask`. Set [`crop_padding`](models/lama.md#mask-crop) with `imaging_request_set_int` to process the masked region with a margin.

For ViTMatte, call `imaging_request_set_mask` with an `IMAGING_GRAY8` trimap (0/128/255) matching the input size. For a binary SAM mask, also set [`trimap_radius`](models/vitmatte.md#inputs). Keep the SAM result alive through the ViTMatte run when passing its mask directly.

## Progress and cancellation

Register a callback before the run with `imaging_request_set_progress_callback(request, callback, user_data)`. Pass NULL for the callback to unregister it. Keep the callback and its data alive through the run.

```c
typedef void (*imaging_progress_callback)(float fraction, void *user_data);
```

A run reports 0 at the start and 1 on success. Intermediate fractions indicate preprocessing, graph execution, and readback. Real-ESRGAN and Real-CUGAN report completed tiles. CPU graph progress estimates work from node counts. Fractions do not predict elapsed time.

Callbacks run synchronously and may run on a CPU worker. Return promptly. Do not throw, reenter the session, or change the request from a callback except to cancel it.

Call `imaging_request_cancel(request)` from another thread or from the callback. The request must remain alive until both the run and the cancellation call return. Cancellation persists across runs. Call `imaging_request_reset_cancel(request)` before reusing a cancelled request. Only the cancel operation may overlap a run on that request.

The CPU backend checks for cancellation between operations. GPU work already submitted finishes before cancellation takes effect. The runtime also checks at stage and tile boundaries and between MoGe-3 refinement steps. An interrupted run returns `IMAGING_ERR_CANCELLED` and a NULL result. Cancellation after the final check does not invalidate a completed result.

## Tracking

For [RF-DETR Nano](models/rf_detr.md#video-tracking), set the `image.detect` request score threshold to `0.1f`. Pass the array from `imaging_result_get_detections` to `imaging_session_update_tracks(session, data, count, &tracks, &track_count)` once per frame in presentation order. Use the same pixel coordinate system throughout. Pass at most 300 detections. Pass NULL and zero for an empty frame. Running inference alone does not advance the tracker.

Call `imaging_session_set_track_params(session, score_threshold, max_lost_frames)` to start a new RF-DETR video with IDs starting at 1. The tracking score threshold defaults to 0.5 and accepts 0.1–0.9 inclusive. The lost track limit defaults to 30 frames and accepts any nonnegative `int`. Invalid values (including NaN) and non-RF-DETR sessions return `IMAGING_ERR_INVALID_ARGUMENT` without changing settings or tracking state. Call `imaging_session_reset_tracks(session)` on seek or video change to keep the current settings.

The session owns the returned `const imaging_track *` until its next successful update, parameter change, reset or destruction. Zero tracks returns NULL and a count of zero. Failed updates preserve tracking state. Serialize updates, parameter changes and resets with session runs.

## Results

For `image.pose`, call `imaging_request_add_pose_box(request, x0, y0, x1, y1)` for up to 300 nonempty in-bounds person boxes with exclusive right and bottom edges. The default is one full-image box. Read `poses` with `imaging_result_get_map` (IMAGING_F32_MAP, width 133, height equal to the box count, three channels). Each triple at `map.data + 3 * (person * 133 + joint)` contains [x, y and score](models/dwpose.md#output). [RTMW-L scores](models/rtmw.md#output) are normalized to [0, 1]. Read `image` with `imaging_result_get_image` (original-size RGB8). Set drawing layers with `imaging_request_set_int(request, "pose_parts", bits)` (body 1, hands 2, face 4, default 7) and the drawing threshold with `imaging_request_set_score_threshold` (0–1, default 0.3).

For `image.landmark_face`, `imaging_result_count` returns zero when no face passes both thresholds. Otherwise, read `landmarks` with `imaging_result_get_matrix` (478 × 3, row-major xyz) and `blendshapes` with `imaging_result_get_vector` (52 floats in [MediaPipe order](models/face_landmarker.md#output)). Use `imaging_request_set_score_threshold` to set both thresholds.

For `image.detect_face`, set a finite threshold in [0, 1] with `imaging_request_set_score_threshold` (default 0.9). The single output `faces` has format `IMAGING_FACES`, width equal to the face count, height 1 and one channel. `imaging_result_get_faces(result, "faces", &data, &count)` returns `IMAGING_OK`, NULL data and count 0 for an empty result. Each `imaging_face` contains float `x0, y0, x1, y1`, `landmarks[5][2]` and `score`. See [coordinates and point order](models/yunet.md#output).

For `image.detect`, `imaging_result_count` returns 1 even when no objects match. The `detections` output has format `IMAGING_DETECTIONS`, width equal to the detection count, and height and channels both 1. An empty output returns `IMAGING_OK`, NULL data and count 0.

Enumerate outputs with `imaging_result_count` and `imaging_result_name`. Use `imaging_result_info` for format and dimensions. Output pointers remain valid until `imaging_result_free`.

| Accessor                          | Data                                             |
| --------------------------------- | ------------------------------------------------ |
| `imaging_result_get_map`          | Float32 HWC depth, confidence, normals or points |
| `imaging_result_depth_kind`       | Metric Z, relative Z or relative inverse depth   |
| `imaging_result_get_image`        | RGB8, RGBA8 or GRAY8 image, or GRAY8 mask        |
| `imaging_result_get_matrix`       | Row-major intrinsics, extrinsics or landmarks    |
| `imaging_result_get_tracks`       | `const imaging_mask_track *` and element count   |
| `imaging_result_get_faces`        | `const imaging_face *` and element count         |
| `imaging_result_get_detections`   | `const imaging_detection *` and element count    |
| `imaging_result_get_text`         | UTF-8 string pointer and byte count              |
| `imaging_result_get_vector`       | Float pointer and element count                  |
| `imaging_result_get_logit_params` | Raw logit scale and bias for SigLIP 2 embeddings |

## Memory and errors

Sessions on the same model and device share weights. `imaging_session_memory` reports shared weights plus session workspace in bytes, excluding driver allocations. Query each part with `imaging_session_weight_memory` and `imaging_session_workspace_memory`. Call `imaging_trim_pools` between runs to release the graph and workspace while retaining weights.

On failure, read `imaging_last_error()` on the same thread. A failed run sets the output result handle to NULL. Use `imaging_abi_version()` for the packed ABI version (1.0.10 is `0x01000a`) and `imaging_build_version()` for the build identifier.
