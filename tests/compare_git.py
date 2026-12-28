"""Compare greedy GIT captions with Transformers 4.57.3."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
hf = root.parent / "ggen/models/huggingface.co"
clip = root / "tests/upstream/videoprism/videoprism/assets/water_bottle_drumming.mp4"


def sample(path):
    import numpy as np

    shape = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            path,
        ],
        text=True,
    )
    w, h = map(int, shape.strip().split(","))
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-map",
            "0:V:0",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )
    frames = np.frombuffer(data, dtype=np.uint8).reshape(-1, h, w, 3)
    return [frames[(2 * i + 1) * len(frames) // 12] for i in range(6)]


def reference(directory, path, video):
    import torch
    from PIL import Image
    from transformers import (
        BertTokenizerFast,
        CLIPImageProcessor,
        GitConfig,
        GitForCausalLM,
        VideoMAEImageProcessor,
    )

    model = GitForCausalLM(GitConfig.from_pretrained(directory))
    state = torch.load(
        directory / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    model.load_state_dict(
        {
            key.replace("img_temperal_embedding", "img_temporal_embedding"): value
            for key, value in state.items()
            if not key.endswith(".position_ids")
        }
    )
    model.eval()
    tokenizer = BertTokenizerFast.from_pretrained(directory)
    if video:
        images = sample(path)
        processor = VideoMAEImageProcessor.from_pretrained(directory)
    else:
        images = Image.open(path).convert("RGB")
        processor = CLIPImageProcessor.from_pretrained(directory)
    pixels = processor(images, return_tensors="pt").pixel_values
    with torch.inference_mode():
        ids = model.generate(
            pixel_values=pixels, max_new_tokens=32, do_sample=False, num_beams=1
        )
    return tokenizer.decode(
        ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--variant", choices=["coco", "vatex"])
    args = parser.parse_args()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    for variant, path in [("coco", args.image), ("vatex", clip)]:
        if args.variant and args.variant != variant:
            continue
        model = f"git-base-{variant}"
        precision = "f16" if args.f16 else "f32"
        weights = hf / "shiwano/git-gguf" / f"{model}-{precision}.gguf"
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        target = root / "tests/reference/git" / f"{model}-{digest}.txt"
        if args.reference or not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = reference(hf / "microsoft" / model, path, variant == "vatex")
            target.write_text(expected + "\n", encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [
                    cli,
                    "-m",
                    weights,
                    "-i",
                    path,
                    "-o",
                    directory,
                    "--backend",
                    args.backend,
                    "--threads",
                    "10",
                ],
                check=True,
            )
            actual = (Path(directory) / "caption.txt").read_text(encoding="utf-8")
        expected = target.read_text(encoding="utf-8")
        print(model, precision, args.backend, actual.strip())
        if expected != actual:
            raise SystemExit(f"expected {expected!r}, got {actual!r}")


if __name__ == "__main__":
    main()
