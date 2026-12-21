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
                nn.Sequential(nn.Conv2d(2 * dim, 4 * dim, 1, bias=False), nn.PixelShuffle(2))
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
        net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["params"])
        precision = "f16" if args.f16 else "f32"
        model = hf / "shiwano/nafnet-gguf" / f"{name.lower()}-{precision}.gguf"
    else:
        checkpoint, model = path / "fixture.pth", path / "fixture.gguf"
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
    Image.fromarray(rgb).save(path / "in.png")
    output = path / "out"
    subprocess.run(
        [args.cli, "-m", model, "-i", path / "in.png", "-o", output, "--backend", args.backend],
        check=True,
    )
    expected = net(torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255)
    expected = (expected[0].permute(1, 2, 0).clamp(0, 1) * 255).round().numpy()
    actual = np.array(Image.open(output / "image.png"))
    np.testing.assert_equal(actual.shape, rgb.shape)
    error = np.abs(expected - actual)
    print(name, "RGB8 MAE", error.mean(), "max", error.max(), flush=True)
    strict = args.backend == "cpu" and not args.f16
    assert error.mean() < (0.01 if strict else 0.5)
    assert error.max() <= (1 if strict else 6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cli")
    parser.add_argument("backend")
    parser.add_argument("session")
    parser.add_argument("--real", type=Path, metavar="IMAGE")
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    for width in ([32, 64] if args.real else [32]):
        for dataset in ("SIDD", "GoPro"):
            with tempfile.TemporaryDirectory() as directory:
                run(args, Path(directory), dataset, width)


if __name__ == "__main__":
    main()
