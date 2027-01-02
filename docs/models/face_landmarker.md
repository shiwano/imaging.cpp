# MediaPipe Face Landmarker

[Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) runs BlazeFace, FaceMesh V2 and the blendshape MLP-Mixer on a single image. Each request processes the highest-scoring face independently.

## Quick start

Save [mediapipe-face-landmarker-f32.gguf](https://huggingface.co/shiwano/mediapipe-face-landmarker-gguf/resolve/main/mediapipe-face-landmarker-f32.gguf) under `models/`.

```sh
build/cpu/imaging-cli -m models/mediapipe-face-landmarker-f32.gguf -i input.jpg -o output/face
jq '.[].blendshapes | {jawOpen, eyeBlinkLeft, eyeBlinkRight, mouthSmileLeft, mouthSmileRight}' output/face/face_landmarks.json
```

## Output

`image.landmark_face` writes `face_landmarks.json` with one object in an array or `[]` if no face passes. `--score-threshold` sets both minimum detection confidence (inclusive) and face presence (exclusive), default 0.5.

- `landmarks` contains 478 `[x, y, z]` triples including the irises. x and y are normalized by image width and height from the top left, increasing right and down. Coordinates may fall outside the image. z is relative depth scaled by the projected crop width in normalized image space. Smaller values are closer to the camera.
- `blendshapes` maps 52 [MediaPipe names](https://github.com/google-ai-edge/mediapipe/blob/v0.10.32/mediapipe/tasks/cc/vision/face_landmarker/face_blendshapes_graph.cc#L64-L116) to independent coefficients in [0, 1]. The C API vector follows the same order, starting with `_neutral` at index 0. `eyeBlinkLeft`, `eyeBlinkRight` and `jawOpen` are at indices 9, 10 and 25.

## Conversion

Download [face_landmarker.task](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/cfb66f449dc5cb9f8dada3d52174d4cdae1c9ef1/face_landmarker.task). Use tflite 2.18.0, NumPy and PyTorch.

```sh
python scripts/convert/face_landmarker.py face_landmarker.task mediapipe-face-landmarker-f32.gguf
python scripts/convert/face_landmarker.py face_landmarker.task mediapipe-face-landmarker-f16.gguf --f16
```

See [reference comparisons](../testing.md#mediapipe-face-landmarker) and [backend results](../backends.md#mediapipe-face-landmarker).
