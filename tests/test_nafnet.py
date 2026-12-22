import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

root = Path(__file__).resolve().parents[1]
hf = root.parent / "ggen/models/huggingface.co"


class Block(nn.Module):
    def __init__(self, dim, kernel):
        super().__init__()
        self.kernel = kernel
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.conv1 = nn.Conv2d(dim, dim * 2, 1)
        self.conv2 = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2)
        self.conv3 = nn.Conv2d(dim, dim, 1)
        self.conv4 = nn.Conv2d(dim, dim * 2, 1)
        self.conv5 = nn.Conv2d(dim, dim, 1)
        self.sca = nn.Sequential(nn.Identity(), nn.Conv2d(dim, dim, 1))
        self.beta = nn.Parameter(torch.full((1, dim, 1, 1), 0.5))
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 0.5))

    def pool(self, x):
        h, w = x.shape[-2:]
        if not self.kernel or max(h, w) <= self.kernel:
            return x.mean((2, 3), keepdim=True)
        kh, kw = min(h, self.kernel), min(w, self.kernel)
        s = F.pad(x.cumsum(-1).cumsum(-2), (1, 0, 1, 0))
        y = s[:, :, kh:, kw:] + s[:, :, :-kh, :-kw]
        y = (y - s[:, :, :-kh, kw:] - s[:, :, kh:, :-kw]) / (kw * kh)
        pad = ((kw - 1) // 2, kw // 2, (kh - 1) // 2, kh // 2)
        return F.pad(y, pad, mode="replicate")

    def forward(self, x):
        y = self.norm1(x.movedim(1, -1)).movedim(-1, 1)
        a, b = self.conv2(self.conv1(y)).chunk(2, 1)
        y = a * b
        x = x + self.beta * self.conv3(y * self.sca(self.pool(y)))
        y = self.norm2(x.movedim(1, -1)).movedim(-1, 1)
        a, b = self.conv4(y).chunk(2, 1)
        return x + self.gamma * self.conv5(a * b)


class NAFNet(nn.Module):
    def __init__(self, width, sidd):
        super().__init__()
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()

        def blocks(level, count):
            kernel = 0 if sidd else 384 >> level
            return nn.Sequential(*(Block(width << level, kernel) for _ in range(count)))

        counts = (2, 2, 4, 8) if sidd else (1, 1, 1, 28)
        for i, count in enumerate(counts):
            dim = width << i
            self.encoders.append(blocks(i, count))
            self.downs.append(nn.Conv2d(dim, 2 * dim, 2, stride=2))
        self.middle_blks = blocks(4, 12 if sidd else 1)
        for i in reversed(range(4)):
            dim = width << i
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(2 * dim, 4 * dim, 1, bias=False), nn.PixelShuffle(2)
                )
            )
            self.decoders.append(blocks(i, 2 if sidd else 1))

    def forward(self, rgb):
        h, w = rgb.shape[-2:]
        padded = F.pad(rgb, (0, -w % 16, 0, -h % 16))
        x = self.intro(padded)
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            skips.append(encoder(x))
            x = down(skips[-1])
        x = self.middle_blks(x)
        for up, decoder in zip(self.ups, self.decoders):
            x = decoder(up(x) + skips.pop())
        return (self.ending(x) + padded)[:, :, :h, :w]


@torch.no_grad()
def run(args, path, dataset, width):
    net = NAFNet(width, dataset == "SIDD")
    name = f"NAFNet-{dataset}-width{width}"
    if args.real:
        checkpoint = hf / "nyanko7/nafnet-models" / f"{name}.pth"
        net.load_state_dict(
            torch.load(checkpoint, weights_only=True, map_location="cpu")["params"]
        )
        precision = "f16" if args.f16 else "f32"
        model = hf / "shiwano/nafnet-gguf" / f"{name.lower()}-{precision}.gguf"
    else:
        checkpoint, model = path / "fixture.pth", path / "fixture.gguf"
        if args.backend == "cuda" and args.f16 and dataset == "SIDD":
            # The gate exceeds F16 range, but the residual branch contributes zero.
            net.get_parameter("encoders.0.0.conv4.bias").fill_(300)
            net.get_parameter("encoders.0.0.gamma").zero_()
        torch.save({"params": net.state_dict()}, checkpoint)
        subprocess.run(
            [sys.executable, root / "scripts/convert/nafnet.py", checkpoint, model]
            + (["--f16"] if args.f16 else []),
            check=True,
        )
    subprocess.run([args.session, model, args.backend], check=True)
    if args.real:
        with Image.open(args.real) as source:
            rgb = np.array(source.convert("RGB").resize((405, 389)))
    else:
        w = 401 if dataset == "GoPro" else 31
        rgb = np.random.default_rng(7).integers(0, 256, size=(19, w, 3), dtype=np.uint8)
    actual = infer(args, path, model, rgb, "out")
    expected = net(torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255)
    expected = (expected[0].permute(1, 2, 0).clamp(0, 1) * 255).round().numpy()
    compare(name, actual, expected, args.backend == "cpu" and not args.f16)


def infer(args, path, model, rgb, output):
    Image.fromarray(rgb).save(path / "in.png")
    subprocess.run(
        [
            args.cli,
            "-m",
            model,
            "-i",
            path / "in.png",
            "-o",
            path / output,
            "--backend",
            args.backend,
        ],
        check=True,
    )
    return np.array(Image.open(path / output / "image.png"))


def compare(name, actual, expected, strict=False):
    np.testing.assert_equal(actual.shape, expected.shape)
    error = np.abs(expected.astype(np.float32) - actual)
    print(name, "RGB8 MAE", error.mean(), "max", error.max(), flush=True)
    assert error.mean() < (0.01 if strict else 0.5)
    assert error.max() <= (1 if strict else 6)


def large(args, path, dataset, width):
    name = f"nafnet-{dataset.lower()}-width{width}"
    rng = np.random.default_rng(42)
    with Image.open(args.real) as image:
        source = image.convert("RGB")
    for w, h in [(1280, 768), (1920, 1080)]:
        if dataset == "SIDD":
            rgb = np.asarray(source.resize((640, 384)).resize((w, h)), dtype=float)
            rgb = rgb + rng.normal(0, 25, (h, w, 1))
        else:
            rgb = np.asarray(source.resize((w, h)), dtype=float)
            blurred = np.zeros_like(rgb)
            for i in range(-7, 8):
                blurred += np.roll(rgb, i, axis=1)
            rgb = blurred / 15
        rgb = rgb.clip(0, 255).round().astype(np.uint8)
        results = []
        for precision in ("f32", "f16"):
            model = hf / "shiwano/nafnet-gguf" / f"{name}-{precision}.gguf"
            results.append(infer(args, path, model, rgb, f"{h}-{precision}"))
        compare(f"{name} {w}x{h}", results[1], results[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cli")
    parser.add_argument("backend")
    parser.add_argument("session")
    parser.add_argument("--real", type=Path, metavar="IMAGE")
    parser.add_argument("--f16", action="store_true")
    parser.add_argument(
        "--large",
        action="store_true",
        help="compare CUDA F16 and F32 at 1280x768 and 1920x1080",
    )
    args = parser.parse_args()
    if args.large and (not args.real or args.backend != "cuda" or args.f16):
        parser.error("--large requires cuda and --real IMAGE and runs both precisions")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    for width in [32, 64] if args.real else [32]:
        for dataset in ("SIDD", "GoPro"):
            with tempfile.TemporaryDirectory() as directory:
                test = large if args.large else run
                test(args, Path(directory), dataset, width)


if __name__ == "__main__":
    main()
