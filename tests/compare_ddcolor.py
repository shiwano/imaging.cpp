import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

tests = Path(__file__).resolve().parent
root = tests.parent
hf = root.parent / "ggen/models/huggingface.co"


def reference():
    sys.path.insert(0, str(tests / "upstream/DDColor"))
    from ddcolor import ColorizationPipeline, DDColor

    source = hf / "piddnad/ddcolor_paper_tiny"
    model = DDColor(**json.loads((source / "config.json").read_text()))
    model.load_state_dict(
        torch.load(source / "pytorch_model.bin", map_location="cpu", weights_only=True)
    )
    return ColorizationPipeline(model, device="cpu")


def compare(gray, expected, actual):
    def lab(bgr):
        return cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)

    source = lab(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    output, target = lab(actual), lab(expected)
    delta = np.linalg.norm(output - target, axis=2)
    lightness = np.abs(output[:, :, 0] - source[:, :, 0])
    edge = cv2.dilate(cv2.Canny(gray, 80, 160), np.ones((5, 5), np.uint8)) > 0
    chroma = np.linalg.norm(output[:, :, 1:] - target[:, :, 1:], axis=2)
    return {
        "mean_de76": float(delta.mean()),
        "p99_de76": float(np.percentile(delta, 99)),
        "mean_abs_dL": float(lightness.mean()),
        "edge_ab_error": float(chroma[edge].mean()) if edge.any() else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, nargs="+")
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    pipeline = reference()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    model = hf / f"shiwano/ddcolor-gguf/ddcolor-tiny-{precision}.gguf"
    for path in args.image:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(path)
        expected = pipeline.process(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        out = tests / "reference" / f"ddcolor-{path.stem}-{args.backend}-{precision}"
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "gray.png"), gray)
        cv2.imwrite(str(out / "reference.png"), expected)
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [
                    cli,
                    "-m",
                    model,
                    "-i",
                    out / "gray.png",
                    "-o",
                    directory,
                    "--backend",
                    args.backend,
                    "--threads",
                    "10",
                ],
                check=True,
            )
            actual = cv2.imread(str(Path(directory) / "image.png"), cv2.IMREAD_UNCHANGED)
        assert actual is not None and actual.shape == expected.shape
        cv2.imwrite(str(out / "image.png"), actual)
        metrics = compare(gray, expected, actual)
        print(path.name, metrics, flush=True)
        assert metrics["mean_de76"] < 1 and metrics["p99_de76"] < 5


if __name__ == "__main__":
    main()
