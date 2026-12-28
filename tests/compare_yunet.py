import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.data import astronaut

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co"
checkpoint = models / "opencv/face_detection_yunet/face_detection_yunet_2023mar.onnx"


def cases():
    image = astronaut()[:, :, ::-1].copy()
    yield "blank", np.zeros((71, 93, 3), np.uint8), 0.9, 0
    yield "single", cv2.resize(image[20:221, 135:326], (382, 402)), 0.9, 1
    yield "pair", np.hstack((image, image[:, ::-1])), 0.9, 2
    for name, crop in [("small", image), ("edge", image[:333, 184:499])]:
        for scale in (1, 0.5, 0.25):
            resized = cv2.resize(crop, None, fx=scale, fy=scale)
            yield f"{name}-{scale}", resized, 0.9, int(scale > 0.25)
            if scale == 0.25:
                yield f"{name}-relaxed", resized, 0.5, 1


def decode(image, threshold):
    h, w = image.shape[:2]
    padded = np.pad(image, ((0, -h % 32), (0, -w % 32), (0, 0)))
    net = cv2.dnn.readNetFromONNX(str(checkpoint))
    net.setInput(cv2.dnn.blobFromImage(padded))
    names = net.getUnconnectedOutLayersNames()
    outputs = dict(zip(names, net.forward(names), strict=True))
    candidates = []
    for stride in (8, 16, 32):
        cls, obj, box, points = (
            torch.from_numpy(outputs[f"{key}_{stride}"][0])
            for key in ("cls", "obj", "bbox", "kps")
        )
        score = (cls * obj).sqrt()
        indices = torch.where(score[:, 0] >= threshold)[0]
        cols = padded.shape[1] // stride
        grid = torch.stack((indices % cols, indices // cols), dim=1)
        center = (grid + box[indices, :2]) * stride
        size = box[indices, 2:].exp() * stride
        landmarks = (grid.repeat(1, 5) + points[indices]) * stride
        candidates.append(
            torch.cat((center - size / 2, size, landmarks, score[indices]), dim=1)
        )
    rows = torch.cat(candidates)
    if len(rows) < 2:
        return rows.numpy()
    keep = cv2.dnn.NMSBoxes(
        rows[:, :4].int().tolist(), rows[:, 14].tolist(), threshold, 0.3, top_k=5000
    )
    return rows.numpy()[keep]


def compare(reference, faces):
    remaining = list(faces)
    assert len(reference) == len(remaining)
    assert all(a["score"] >= b["score"] for a, b in zip(faces, faces[1:]))
    iou, landmark, score = 1.0, 0.0, 0.0
    for row in reference:
        lo, hi = row[:2], row[:2] + row[2:4]
        boxes = np.array([f["box"] for f in remaining])
        a, b = boxes[:, :2], boxes[:, 2:]
        overlap = np.maximum(0, np.minimum(hi, b) - np.maximum(lo, a)).prod(axis=1)
        ratios = overlap / ((hi - lo).prod() + (b - a).prod(axis=1) - overlap)
        index = ratios.argmax()
        face = remaining.pop(index)
        iou = min(iou, ratios[index])
        delta = row[4:14].reshape(5, 2) - face["landmarks"]
        landmark = max(landmark, np.linalg.norm(delta, axis=1).max())
        score = max(score, abs(float(row[14]) - face["score"]))
    return iou, landmark, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    weights = models / f"shiwano/yunet-gguf/yunet-{precision}.gguf"
    out = root / "tests/reference/yunet" / f"{args.backend}-{precision}"
    out.mkdir(parents=True, exist_ok=True)
    for name, image, threshold, count in cases():
        detector = cv2.FaceDetectorYN.create(
            str(checkpoint), "", image.shape[1::-1], threshold
        )
        reference = detector.detect(image)[1]
        if reference is None:
            reference = np.empty((0, 15))
        assert len(reference) == count, (name, reference)
        np.testing.assert_allclose(decode(image, threshold), reference, atol=0.0001)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.png"
            assert cv2.imwrite(str(path), image)
            command = [
                cli,
                "-m",
                weights,
                "-i",
                path,
                "-o",
                temp,
                "--backend",
                args.backend,
            ]
            if threshold != 0.9:
                command.extend(["--score-threshold", str(threshold)])
            subprocess.run(command, check=True)
            faces = json.loads((path.parent / "faces.json").read_text())
        (out / f"{name}.json").write_text(
            json.dumps(dict(opencv=reference.tolist(), faces=faces))
        )
        iou, error, score = compare(reference, faces)
        print(
            f"{name} count={len(faces)} IoU={iou:.7f} landmark_px={error:.6f} score_error={score:.7f}",
            flush=True,
        )
        assert iou > 0.99 and error < 0.25 and score < 0.005


if __name__ == "__main__":
    main()
