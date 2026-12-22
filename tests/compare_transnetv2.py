import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models"
shiwano = models / "huggingface.co/shiwano"
examples = root / "tests/upstream/moge/example_images"


def encode(path, images):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "256x144", "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgr0", path],
        input=b"".join(frame.tobytes() for frame in images), check=True,
    )
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", path, "-fps_mode", "passthrough",
         "-s", "48x27", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    )
    return np.frombuffer(raw, np.uint8).reshape(len(images), 27, 48, 3)


@torch.inference_mode()
def predict(model, frames):
    padded = np.pad(frames, ((25, 25 + (-len(frames)) % 50), (0, 0), (0, 0), (0, 0)), mode="edge")
    scores = []
    for offset in range(0, len(frames), 50):
        logits, _ = model(torch.from_numpy(padded[None, offset:offset + 100]))
        scores.extend(logits.sigmoid()[0, 25:75, 0].tolist())
    return np.array(scores[:len(frames)])


def scenes(scores, threshold):
    stable = np.flatnonzero(scores <= threshold)
    runs = np.split(stable, np.flatnonzero(np.diff(stable) > 1) + 1)
    return [[int(r[0]), min(int(r[-1]) + 1, len(scores) - 1)] for r in runs if len(r)] or [[0, len(scores) - 1]]


def search(command, directory, images, shots):
    weights = shiwano / "siglip-gguf/siglip2-base-patch16-256-f16.gguf"

    def embed(*args):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([*command, "-m", weights, *args, "-o", tmp], check=True)
            return np.load(Path(tmp) / "embedding.npy")

    query = "A photo of a mountain."
    text = embed("--text", query)
    hits = []
    for start, end in shots:
        index = (start + end) // 2
        thumbnail = directory / f"frame-{index}.png"
        images[index].save(thumbnail)
        score = float(text @ embed("-i", thumbnail))
        hits.append(dict(shot=[start, end], score=score, thumbnail=thumbnail.name))
    hits.sort(key=lambda hit: -hit["score"])
    print(query, hits, flush=True)
    (directory / "search.json").write_text(json.dumps(dict(query=query, hits=hits), indent=2))
    assert len(hits) == 3 and hits[0]["shot"][0] <= 60 <= hits[0]["shot"][1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(root / "tests/upstream/transnetv2/inference-pytorch"))
    from transnetv2_pytorch import TransNetV2

    torch.set_num_threads(10)
    model = TransNetV2().eval()
    checkpoint = models / "github.com/soCzech/TransNetV2/transnetv2-pytorch-weights.pth"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    precision = "f16" if args.f16 else "f32"
    weights = shiwano / "transnetv2-gguf" / f"transnetv2-{precision}.gguf"
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    command = [cli, "--backend", args.backend, "--threads", "10"]

    def load(path):
        return Image.open(path).convert("RGB").resize((256, 144))

    a, b, c = load(args.image), load(examples / "05_Mountain.jpg"), load(examples / "07_Breads.jpg")
    cases = {
        "still": [a] * 50,
        "short": [b] * 3 + [c] * 4,
        "cut": [load(examples / "02_Office.jpg")] * 40 + [b] * 40 + [c] * 40,
        "fade": [a] * 44 + [Image.blend(a, b, i / 12) for i in range(1, 12)] + [b] * 45,
    }
    for name, images in cases.items():
        directory = root / "tests/reference" / f"{weights.stem}-{args.backend}-{name}"
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "test's clip.mkv"
            frames = encode(video, images)
            expected = predict(model, frames)
            threshold = 0.25 if name == "fade" else 0.5
            def detect(value):
                out = Path(tmp) / str(value)
                flags = [] if value == 0.5 else ["--score-threshold", str(value)]
                subprocess.run([*command, "-m", weights, "-i", video, "-o", out, *flags], check=True)
                return json.loads((out / "shots.json").read_text())

            output = detect(threshold)
            if name == "short":
                for value in (0, 0.00006):
                    edge = detect(value)
                    assert edge["probabilities"] == output["probabilities"]
                    assert edge["shots"] == scenes(expected, value)
        (directory / "shots.json").write_text(json.dumps(output))
        np.save(directory / "reference.npy", expected)
        actual = np.array(output["probabilities"])
        assert actual.shape == expected.shape and output["threshold"] == threshold
        print(name, abs(actual - expected).max(), output["shots"], scenes(expected, threshold), flush=True)
        np.testing.assert_allclose(actual, expected, atol=0.001 if args.f16 else 0.0001, rtol=0)
        assert output["shots"] == scenes(expected, threshold)
        if args.search and name == "cut":
            search(command, directory, images, output["shots"])


if __name__ == "__main__":
    main()
