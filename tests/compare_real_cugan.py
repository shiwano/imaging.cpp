import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models"
source = models / "github.com/bilibili/ailab/Real-CUGAN/updated_weights"
gguf = models / "huggingface.co/shiwano/real-cugan-gguf"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    sys.path.insert(0, str(root / "tests/upstream/real_cugan/Real-CUGAN"))
    from upcunet_v3 import RealWaifuUpScaler

    torch.set_num_threads(6)
    for scale in (2, 4):
        weights = gguf / f"real-cugan-x{scale}-conservative-{precision}.gguf"
        checkpoint = source / f"up{scale}x-latest-conservative.pth"
        reference = RealWaifuUpScaler(scale, checkpoint, False, "cpu")
        for width, height in [(81, 63), (257, 259)]:
            image = Image.open(args.image).convert("RGB").resize((width, height))
            expected = reference(np.array(image), 0, 0, 1)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                image.save(path / "input.png")
                subprocess.run(
                    [cli, "-m", weights, "-i", path / "input.png", "-o", path, "--backend", args.backend],
                    check=True,
                )
                output = Image.open(path / "image.png")
                assert output.mode == "RGB" and output.size == (width * scale, height * scale)
                actual = np.array(output)
            directory = root / "tests/reference" / f"{weights.stem}-{args.image.stem}-{width}-{args.backend}"
            directory.mkdir(parents=True, exist_ok=True)
            Image.fromarray(expected).save(directory / "reference.png")
            Image.fromarray(actual).save(directory / "image.png")
            error = np.abs(expected.astype(float) - actual)
            regions = {"all": error}
            if width > 256:
                seam = 130 * scale
                regions["horizontal"] = error[seam - 4 : seam + 4]
                regions["vertical"] = error[:, seam - 4 : seam + 4]
            for name, diff in regions.items():
                print(directory.name, name, f"MAE {diff.mean():.6f} max {diff.max()}", flush=True)
                strict = args.backend == "cpu" and not args.f16
                assert diff.mean() < (0.01 if strict else 0.2)
                assert diff.max() <= (1 if strict else 6)


if __name__ == "__main__":
    main()
