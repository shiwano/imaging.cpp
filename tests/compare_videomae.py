import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

tests = Path(__file__).resolve().parent
hf = tests.parents[1] / "ggen/models/huggingface.co"
source = hf / "MCG-NJU/videomae-base-finetuned-kinetics"
reference = tests / "reference/videomae"
clips = {"eating_spaghetti.mp4": (640, 360), "short.mkv": (117, 181)}


def generate():
    import torch
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

    model = VideoMAEForVideoClassification.from_pretrained(source).eval()
    processor = VideoMAEImageProcessor.from_pretrained(source)
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", reference / "eating_spaghetti.mp4",
            "-vf", "select=not(mod(n\\,11)),scale=117:181", "-fps_mode", "passthrough",
            "-frames:v", "11", "-c:v", "ffv1", "-pix_fmt", "bgr0", reference / "short.mkv",
        ],
        check=True,
    )
    for name, (width, height) in clips.items():
        raw = subprocess.check_output(
            [
                "ffmpeg", "-v", "error", "-i", reference / name, "-map", "0:V:0",
                "-fps_mode", "passthrough", "-frames:v", "61", "-pix_fmt", "rgb24",
                "-f", "rawvideo", "-",
            ]
        )
        frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
        selected = list(frames[::4])
        selected.extend([selected[-1]] * (16 - len(selected)))
        with torch.inference_mode():
            x = processor(selected, return_tensors="pt").pixel_values
            scores = model(x).logits[0].softmax(0).numpy()
        np.save(reference / f"{name}.npy", scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    if args.generate:
        generate()
        return
    cli = args.cli or tests.parent / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    model = hf / f"shiwano/videomae-gguf/videomae-base-kinetics-{precision}.gguf"
    labels = json.loads((source / "config.json").read_text())["id2label"]
    for name in clips:
        expected = np.load(reference / f"{name}.npy")
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [
                    cli, "-m", model, "-i", reference / name, "-o", directory,
                    "--backend", args.backend, "--threads", "10",
                ],
                check=True,
            )
            rows = json.loads((Path(directory) / "classes.json").read_text())
        ids = [row["class_id"] for row in rows]
        assert sorted(ids) == list(range(400))
        assert all(row["label"] == labels[str(row["class_id"])] for row in rows)
        scores = np.array([row["score"] for row in rows])
        assert (scores >= 0).all() and abs(scores.sum() - 1) < 1e-5
        assert (np.diff(scores) <= 0).all()
        delta = np.max(np.abs(scores - expected[ids]))
        print(name, args.backend, precision, "max_abs", delta, "top3", rows[:3], flush=True)
        assert ids[:3] == np.argsort(-expected)[:3].tolist()
        assert delta < 0.005


if __name__ == "__main__":
    main()
