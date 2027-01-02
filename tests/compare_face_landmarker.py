import argparse
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import tflite
import torch
import torch.nn.functional as F
from skimage.data import astronaut

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co"
bundle = models / "litert-community/MediaPipe-FaceLandmarker/face_landmarker.task"
subset = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58,
    61, 63, 65, 66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107,
    109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157,
    158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197,
    234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293,
    295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
    336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384,
    385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468,
    469, 470, 471, 472, 473, 474, 475, 476, 477,
]


def mixer_weights():
    with zipfile.ZipFile(bundle) as archive:
        model = tflite.Model.GetRootAs(archive.read("face_blendshapes.tflite"))
    graph = model.Subgraphs(0)
    weights = {}
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        if (
            model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
            == tflite.BuiltinOperator.DEQUANTIZE
        ):
            tensor = graph.Tensors(op.Inputs(0))
            raw = model.Buffers(tensor.Buffer()).DataAsNumpy()
            weights[op.Outputs(0)] = torch.tensor(raw.view("<f2"), dtype=torch.float32)
    return weights


def mixer(weights, points, width, height):
    def linear(x, w, b):
        return F.linear(x, weights[w].reshape(len(weights[b]), -1), weights[b])

    x = torch.tensor(points[subset, :2], dtype=torch.float32) * torch.tensor(
        [width, height]
    )
    x -= x.mean(0)
    x *= 0.5 / x.norm(dim=1).mean()
    x = linear(linear(x.T, 236, 214).T, 220, 226)
    x = torch.cat((weights[203][None], x))
    for i, (scale, w, b, proj, bias) in enumerate(
        [
            (230, 241, 227, 202, 197),
            (210, 225, 198, 196, 232),
            (224, 234, 233, 207, 206),
            (201, 211, 205, 237, 212),
            (240, 219, 213, 242, 238),
            (221, 208, 239, 228, 222),
            (235, 199, 223, 231, 243),
            (215, 209, 244, 216, 217),
        ]
    ):
        y = F.layer_norm(x, (64,), weights[scale], eps=weights[218].item())
        if not i % 2:
            y = y.T
        y = linear(linear(y, w, b).relu(), proj, bias)
        x = x + (y if i % 2 else y.T)
    return linear(x[0], 200, 229).sigmoid().numpy()


def cases():
    image = astronaut()
    yield "blank", np.zeros((71, 93, 3), np.uint8)
    yield "full", image
    yield "portrait", image[20:253, 135:326]
    yield "landscape", image[10:221, 47:414]
    matrix = cv2.getRotationMatrix2D((225, 125), -27, 1)
    yield "rotated", cv2.warpAffine(image, matrix, (512, 512))[10:245, 98:361]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    precision = "f16" if args.f16 else "f32"
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    gguf = (
        models
        / f"shiwano/mediapipe-face-landmarker-gguf/mediapipe-face-landmarker-{precision}.gguf"
    )
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(bundle)),
        output_face_blendshapes=True,
    )
    torch.set_num_threads(1)
    weights = mixer_weights()
    with (
        vision.FaceLandmarker.create_from_options(options) as detector,
        tempfile.TemporaryDirectory() as tmp,
    ):
        for name, image in cases():
            out = Path(tmp) / name
            path = out.with_suffix(".png")
            assert cv2.imwrite(str(path), image[:, :, ::-1])
            ref = detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=image.copy())
            )
            subprocess.run(
                [cli, "-m", gguf, "-i", path, "-o", out, "--backend", args.backend],
                check=True,
            )
            faces = json.loads((out / "face_landmarks.json").read_text())
            assert len(faces) == len(ref.face_landmarks) == int(name != "blank")
            if not faces:
                continue
            points = np.array([[p.x, p.y, p.z] for p in ref.face_landmarks[0]])
            scores = {s.category_name: s.score for s in ref.face_blendshapes[0]}
            actual = faces[0]
            assert list(scores) == list(actual["blendshapes"])
            predicted = np.array(actual["landmarks"])
            values = np.array(list(actual["blendshapes"].values()))
            assert predicted.shape == (478, 3) and values.shape == (52,)
            assert np.all((values >= 0) & (values <= 1))
            xyz = np.abs(predicted - points).max()
            blend = np.abs(values - list(scores.values())).max()
            torch_error = np.abs(
                values - mixer(weights, predicted, image.shape[1], image.shape[0])
            ).max()
            print(
                name,
                f"xyz={xyz:.6g} blend={blend:.6g} mixer={torch_error:.6g}",
                flush=True,
            )
            assert xyz < 0.001 and blend < 0.01 and torch_error < 0.005


if __name__ == "__main__":
    main()
