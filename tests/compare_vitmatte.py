import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from transformers import VitMatteForImageMatting, VitMatteImageProcessor

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co"
name = "vitmatte-small-composition-1k"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--input-size", type=int, choices=(512, 1024), default=512)
    args = parser.parse_args()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    weights = models / "shiwano/vitmatte-gguf" / f"{name}-{precision}.gguf"
    image = Image.open(args.image).convert("RGB").resize((485, 379))
    mask = Image.new("L", image.size)
    ImageDraw.Draw(mask).ellipse((-20, 40, 390, 395), fill=255)
    fg = np.asarray(mask.filter(ImageFilter.MinFilter(21))) == 255
    bg = np.asarray(mask.filter(ImageFilter.MaxFilter(21))) == 0
    trimap = np.where(fg, 255, np.where(bg, 0, 128)).astype(np.uint8)
    n = args.input_size
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        image.save(path / "image.png")
        mask.save(path / "binary.png")
        Image.fromarray(trimap).save(path / "trimap.png")

        def run(kind, *options):
            command = [cli, "-m", weights, "-i", path / "image.png", "-o", path / kind,
                       "--backend", args.backend, "--input-size", str(n),
                       "--mask", path / f"{kind}.png", *options]
            subprocess.run(command, check=True)
            alpha = np.array(Image.open(path / kind / "mask.png"))
            rgba = np.array(Image.open(path / kind / "image.png"))
            np.testing.assert_array_equal(rgba[:, :, :3], np.asarray(image))
            np.testing.assert_array_equal(rgba[:, :, 3], alpha)
            np.testing.assert_array_equal(alpha[fg | bg], trimap[fg | bg])
            return alpha

        actual = run("trimap")
        np.testing.assert_array_equal(actual, run("binary", "--trimap-radius", "10"))

    torch.set_num_threads(8)
    checkpoint = models / "hustvl" / name
    processor = VitMatteImageProcessor.from_pretrained(checkpoint)
    model = VitMatteForImageMatting.from_pretrained(checkpoint).eval()
    rgb = image.resize((n, n), Image.Resampling.BILINEAR)
    gray = Image.fromarray(trimap).resize((n, n), Image.Resampling.NEAREST)
    inputs = processor(images=rgb, trimaps=gray, return_tensors="pt")
    with torch.inference_mode():
        alpha = model(**inputs).alphas
        expected = torch.nn.functional.interpolate(alpha, actual.shape, mode="bilinear", align_corners=False)
    error = np.abs(actual - expected[0, 0].numpy() * 255)[trimap == 128]
    print(f"ViTMatte {precision} unknown MAE={error.mean():.4f}, max={error.max():.4f}")
    assert error.mean() < 1 and error.max() < 12


if __name__ == "__main__":
    main()
