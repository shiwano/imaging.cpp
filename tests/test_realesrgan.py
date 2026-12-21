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
models = root.parent / "ggen/models"
sources = models / "github.com/xinntao/Real-ESRGAN"
srvgg = {"realesr-animevideov3": 18, "realesr-general-x4v3": 34}
rrdb = {
    "realesrgan-x2plus": ("v0.2.1/RealESRGAN_x2plus.pth", 2, 23),
    "realesrgan-x4plus": ("v0.1.0/RealESRGAN_x4plus.pth", 4, 23),
    "realesrgan-x4plus-anime-6b": ("v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", 4, 6),
}


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(64, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(96, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(128, 32, 3, padding=1)
        self.conv4 = nn.Conv2d(160, 32, 3, padding=1)
        self.conv5 = nn.Conv2d(192, 64, 3, padding=1)

    def forward(self, x):
        features = [x]
        for layer in (self.conv1, self.conv2, self.conv3, self.conv4):
            features.append(F.leaky_relu(layer(torch.cat(features, 1)), 0.2))
        return x + 0.2 * self.conv5(torch.cat(features, 1))


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = Dense(), Dense(), Dense()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class RRDBNet(nn.Module):
    def __init__(self, scale, blocks):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(12 if scale == 2 else 3, 64, 3, padding=1)
        self.body = nn.Sequential(*(RRDB() for _ in range(blocks)))
        self.conv_body = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_up1 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_up2 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_hr = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_last = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x):
        h, w = x.shape[-2:]
        if self.scale == 2:
            x = F.pixel_unshuffle(F.pad(x, (0, w % 2, 0, h % 2), "reflect"), 2)
        x = self.conv_first(x)
        x = x + self.conv_body(self.body(x))
        for layer in (self.conv_up1, self.conv_up2):
            x = F.leaky_relu(layer(F.interpolate(x, scale_factor=2)), 0.2)
        x = self.conv_last(F.leaky_relu(self.conv_hr(x), 0.2))
        return x[:, :, : h * self.scale, : w * self.scale]


def network(layers):
    body = []
    for i in range(layers - 1):
        body.extend([nn.Conv2d(64 if i else 3, 64, 3, padding=1), nn.PReLU(64)])
    body.append(nn.Conv2d(64, 48, 3, padding=1))
    return nn.Sequential(*body)


@torch.no_grad()
def reference(body, rgb):
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
    if isinstance(body, RRDBNet):
        result = body(x)
    else:
        result = F.pixel_shuffle(body(x), 4) + F.interpolate(x, scale_factor=4)
    return (result[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().numpy()


def run(args, path, name):
    precision = "f16" if args.f16 else "f32"
    if name in rrdb:
        source, scale, blocks = rrdb[name]
        body = RRDBNet(scale, blocks)
    else:
        source, scale = f"v0.2.5.0/{name}.pth", 4
        body = network(srvgg[name])
    if args.real:
        checkpoint = torch.load(sources / source, map_location="cpu", weights_only=True)
        if name in rrdb:
            body.load_state_dict(checkpoint["params_ema"])
        else:
            body.load_state_dict(
                {k.removeprefix("body."): v for k, v in checkpoint["params"].items()}
            )
        model = (
            models
            / "huggingface.co/shiwano/realesrgan-gguf"
            / f"{name}-{precision}.gguf"
        )
    else:
        checkpoint = path / "fixture.pth"
        model = path / "fixture.gguf"
        prefix = "" if name in rrdb else "body."
        torch.save({"params": body.state_dict(prefix=prefix)}, checkpoint)
        subprocess.run(
            [sys.executable, root / "scripts/convert/realesrgan.py", checkpoint, model]
            + (["--f16"] if args.f16 else []),
            check=True,
        )
    subprocess.run([args.session, model, args.backend], check=True)
    h, w = (259, 263) if args.real else (11, 513)
    if scale == 2:
        h, w = (515, 519) if args.real else (9, 13)
    if args.real and name in rrdb and args.backend == "cpu":
        h, w = (9, 519) if scale == 2 else (259, 9)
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
    if args.real and name in rrdb:
        directory = root / "tests/reference"
        directory.mkdir(exist_ok=True)
        np.savez_compressed(directory / f"{name}-{w}x{h}.npz", image=expected)
    error = np.abs(actual.astype(np.int16) - expected)
    strict = args.backend == "cpu" and not args.f16
    limit = 0.01 if strict else 0.5
    regions = []
    for axis, length in enumerate((h, w)):
        rows = np.moveaxis(error, axis, 0)
        regions.extend([rows[:scale].mean(), rows[-scale:].mean()])
        unit = 4 // scale
        if 256 * unit < length <= 320 * unit:
            edge = scale * unit * ((length + 2 * unit - 1) // (2 * unit))
            regions.append(rows[edge - scale : edge + scale].mean())
    print(
        name,
        "RGB8 MAE",
        error.mean(),
        "max",
        error.max(),
        "worst region MAE",
        max(regions),
        flush=True,
    )
    assert error.mean() < limit and max(regions) < limit
    assert error.max() <= (1 if strict else 4)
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
    for name in (*srvgg, *rrdb):
        if not args.real and name == "realesrgan-x4plus":
            continue
        with tempfile.TemporaryDirectory() as directory:
            run(args, Path(directory), name)


if __name__ == "__main__":
    main()
