import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/github.com/xinntao/Real-ESRGAN/v0.2.5.0"


def network(layers):
    body = []
    for i in range(layers - 1):
        body.extend([nn.Conv2d(64 if i else 3, 64, 3, padding=1), nn.PReLU(64)])
    body.append(nn.Conv2d(64, 48, 3, padding=1))
    return nn.Sequential(*body)


@torch.no_grad()
def reference(body, rgb):
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
    result = nn.functional.pixel_shuffle(body(x), 4)
    result += nn.functional.interpolate(x, scale_factor=4, mode="nearest")
    return (result[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().numpy()


def run(args, path, name, layers):
    precision = "f16" if args.f16 else "f32"
    body = network(layers)
    if args.real:
        checkpoint = torch.load(
            models / f"{name}.pth", map_location="cpu", weights_only=True
        )
        body.load_state_dict(
            {k.removeprefix("body."): v for k, v in checkpoint["params"].items()}
        )
        model = models / f"{name}-{precision}.gguf"
    else:
        checkpoint = path / "fixture.pth"
        model = path / "fixture.gguf"
        torch.save({"params": body.state_dict(prefix="body.")}, checkpoint)
        subprocess.run(
            [sys.executable, root / "scripts/convert/realesrgan.py", checkpoint, model]
            + (["--f16"] if args.f16 else []),
            check=True,
        )
    subprocess.run([args.session, model, args.backend], check=True)
    h, w = (259, 263) if args.real else (11, 513)
    image = np.random.default_rng(7).integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    Image.fromarray(image).save(path / "in.png")
    expected = reference(body, image)
    cli = [
        args.cli,
        "-m",
        model,
        "-i",
        path / "in.png",
        "-o",
        path / "result",
        "--backend",
        args.backend,
    ]
    subprocess.run(cli if args.real else cli + ["--benchmark", "1"], check=True)
    result = path / "result/image.png"
    np.testing.assert_equal(list(result.parent.iterdir()), [result])
    actual = np.array(Image.open(result))
    np.testing.assert_equal(actual.shape, expected.shape)
    error = np.abs(actual.astype(np.int16) - expected)
    print(name, "RGB8 MAE", error.mean(), "max", error.max())
    limit = 0.01 if args.backend == "cpu" and not args.f16 else 0.5
    assert error.mean() < limit
    assert error.max() <= (1 if args.backend == "cpu" and not args.f16 else 4)
    if args.real:
        for axis, length in enumerate((h, w)):
            edge = 4 * ((length + 1) // 2)
            assert np.moveaxis(error, axis, 0)[edge - 4 : edge + 4].mean() < limit
    if not args.real:
        assert subprocess.run(cli, capture_output=True).returncode == 1
        assert (
            subprocess.run(cli + ["--tokens", "6"], capture_output=True).returncode == 2
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cli")
    parser.add_argument("backend")
    parser.add_argument("session")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    for name, layers in [("realesr-animevideov3", 18), ("realesr-general-x4v3", 34)]:
        with tempfile.TemporaryDirectory() as directory:
            run(args, Path(directory), name, layers)


if __name__ == "__main__":
    main()
