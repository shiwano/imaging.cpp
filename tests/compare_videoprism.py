import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

tests = Path(__file__).resolve().parent
hf = tests.parents[1] / "ggen/models/huggingface.co"
upstream = tests / "upstream/videoprism"
reference = tests / "reference/videoprism"
texts = [
    "A man drumming on bottles!",
    "Two CATS, asleep.",
    "水のボトル",
    "",
    "dog " * 70,
    "ΟΣ ΟΣΑ",
]


def generate():
    sys.path.insert(0, str(upstream))
    from videoprism import models, tokenizers

    source = hf / "google/videoprism-lvt-base-f16r288"
    checkpoint = source / "flax_lvt_base_f16r288_repeated.npz"
    model = models.get_model("videoprism_lvt_public_v1_base")
    weights = models.load_pretrained_weights(None, str(checkpoint))
    tokenizer = tokenizers.SentencePieceTokenizer(str(source / "sentencepiece.model"))
    ids, padding = models.tokenize_texts(tokenizer, texts)
    reference.mkdir(parents=True, exist_ok=True)
    _, text, _ = model.apply(weights, None, ids, padding)
    np.save(reference / "text.npy", text)
    video = upstream / "videoprism/assets/water_bottle_drumming.mp4"
    rgb = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            video,
            "-vf",
            "fps=3,scale=288:288",
            "-frames:v",
            "19",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    frames = np.frombuffer(rgb, np.uint8).reshape(-1, 288, 288, 3)
    np.save(reference / "frames.npy", frames)
    sampled = frames[(2 * np.arange(16) + 1) * len(frames) // 32]
    embedding, _, _ = model.apply(weights, sampled[None].astype(np.float32) / 255)
    np.save(reference / "video.npy", embedding[0])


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
    model = hf / f"shiwano/videoprism-gguf/videoprism-lvt-base-{precision}.gguf"
    with tempfile.TemporaryDirectory() as directory:

        def compare(name, expected, *options):
            output = Path(directory) / name
            subprocess.run(
                [cli, "-m", model, "--backend", args.backend, "-o", output, *options],
                check=True,
            )
            actual = np.load(output / "embedding.npy")
            assert actual.shape == (768,) and abs(np.linalg.norm(actual) - 1) < 1e-6
            delta = np.max(np.abs(actual - expected))
            print(name, "max_abs", delta, "cosine", actual @ expected)
            assert actual @ expected > 0.9999 and delta < 0.002

        for i, (text, expected) in enumerate(
            zip(texts, np.load(reference / "text.npy"), strict=True)
        ):
            compare(f"text-{i}", expected, "--text", text)
        clip = Path(directory) / "clip.mkv"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "288x288",
                "-i",
                "-",
                "-c:v",
                "ffv1",
                "-pix_fmt",
                "bgr0",
                clip,
            ],
            input=np.load(reference / "frames.npy").tobytes(),
            check=True,
        )
        compare("video", np.load(reference / "video.npy"), "-i", clip)


if __name__ == "__main__":
    main()
