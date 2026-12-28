# YuNet

[YuNet 2023mar](https://huggingface.co/opencv/face_detection_yunet) detects faces and five landmarks per face at the input resolution.

## Quick start

Save [yunet-f32.gguf](https://huggingface.co/shiwano/yunet-gguf/resolve/main/yunet-f32.gguf) under `models/`.

```sh
build/cpu/imaging-cli -m models/yunet-f32.gguf -i input.jpg -o output/faces --score-threshold 0.9
```

## Output

`image.detect_face` returns `faces` in descending score order. The CLI writes an array to `faces.json`, or `[]` when no face matches.

- `box` is `[x0, y0, x1, y1]` from the top left to the bottom right.
- `landmarks` contains five `[x, y]` pairs in this order (subject's right eye, left eye, nose tip, right mouth corner, left mouth corner). In a frontal portrait the subject's right eye appears on the viewer's left.
- Coordinates are floating-point pixels in the original image, measured from the top left, with x increasing right and y down. Boxes and landmarks can extend outside the image.
- `score` is the geometric mean of the classification and objectness probabilities. The default threshold is 0.9. Try 0.5 for small or partially visible faces.

The model takes unscaled BGR values with zero padding on the right and bottom to multiples of 32. It decodes strides 8, 16 and 32. Like OpenCV's [FaceDetectorYN](https://github.com/opencv/opencv/blob/5.1.0/modules/objdetect/src/face_detect.cpp), NMS uses integer-truncated x, y, width and height, a top K of 5000 and an IoU threshold of 0.3.

## Conversion

Install NumPy, PyTorch and ONNX. Download [face_detection_yunet_2023mar.onnx](https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx) ([MIT](../../licenses/YuNet.txt)).

```sh
python scripts/convert/yunet.py face_detection_yunet_2023mar.onnx yunet-f32.gguf
python scripts/convert/yunet.py face_detection_yunet_2023mar.onnx yunet-f16.gguf --f16
```
