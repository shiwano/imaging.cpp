import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.morphology import remove_small_objects

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co"


def reference(image, size, lower, upper, minimum):
    sys.path.insert(0, str(root / "tests/upstream/controlnet_aux/src"))
    from custom_controlnet_aux.lineart_standard import LineartStandardDetector
    from custom_controlnet_aux.teed import TED, TEDDetector

    model = TED()
    checkpoint = models / "TheMistoAI/MistoLine/Anyline/MTEED.pth"
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    base = TEDDetector(model.eval())(image, detect_resolution=size, output_type="np")
    fine = LineartStandardDetector()(
        image,
        guassian_sigma=2,
        intensity_threshold=3,
        detect_resolution=size,
        output_type="np",
    )
    assert isinstance(base, np.ndarray) and isinstance(fine, np.ndarray)
    base = base.astype(np.float32) / 255
    fine = fine.astype(np.float32)
    fine[(fine < lower) | (fine > upper)] = 0
    fine /= 255
    if minimum > 1:
        fine *= remove_small_objects(
            fine.astype(bool), max_size=3 * minimum - 1, connectivity=1
        )
    return np.rint((1 - (1 - base) * (1 - fine))[:, :, 0] * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--input-size", type=int)
    args = parser.parse_args()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    weights = models / "shiwano/anyline-gguf" / f"anyline-{precision}.gguf"
    stripes = np.tile(np.array([100, 101, 120, 120], dtype=np.uint8), (128, 32))
    compare(args, cli, weights, Image.fromarray(stripes).convert("RGB"), 64, "half")
    image = Image.open(args.image).convert("RGB")
    compare(args, cli, weights, image, args.input_size, args.image.stem)
    compare(args, cli, weights, image, 256, "filtered", (32, 180, 4))


def compare(args, cli, weights, image, size, name, params=None):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        image.save(path / "input.png")
        command = [
            cli,
            "-m",
            weights,
            "-i",
            path / "input.png",
            "-o",
            path,
            "--backend",
            args.backend,
        ]
        if size:
            command += ["--input-size", str(size)]
        if params:
            lower, upper, minimum = params
            command += [
                "--lower-bound",
                str(lower),
                "--upper-bound",
                str(upper),
                "--min-size",
                str(minimum),
            ]
        subprocess.run(command, check=True)
        output = Image.open(path / "image.png")
        assert output.mode == "L"
        actual = np.asarray(output)
    size = size or 1280
    expected = reference(np.asarray(image), size, *(params or (0, 255, 12)))
    assert actual.shape == expected.shape
    directory = (
        root / "tests/reference" / f"{weights.stem}-{name}-{size}-{args.backend}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(expected).save(directory / "reference.png")
    Image.fromarray(actual).save(directory / "image.png")
    mae = np.abs(actual.astype(float) - expected).mean()
    missing = np.mean((actual < 128) & (expected >= 128))
    extra = np.mean((actual >= 128) & (expected < 128))
    print(
        directory.name,
        actual.shape,
        f"MAE {mae:.4f} missing {missing:.4%} extra {extra:.4%}",
    )
    assert mae < 2 and missing + extra < 0.02


if __name__ == "__main__":
    main()
