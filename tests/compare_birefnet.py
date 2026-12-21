import argparse
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from references import matte_source, sha256
from safetensors.torch import load_file

root = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def reference(source, checkpoint, rgb, size, matting):
    sys.path.insert(0, str(source.parent))
    model = importlib.import_module(source.name + ".birefnet").BiRefNet().eval()
    model.load_state_dict(load_file(checkpoint))
    pixels = np.array(rgb.resize((size, size), Image.Resampling.BILINEAR))
    x = torch.from_numpy(pixels).permute(2, 0, 1).float() / 255
    x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None]
    mask = model(x[None])[-1].sigmoid()[0, 0].mul(255)
    if matting:
        mask = mask.round()
    return np.asarray(Image.fromarray(mask.byte().numpy()).resize(rgb.size))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--cli", type=Path, default=root / "build/cpu/imaging-cli")
    parser.add_argument("--backend", default="cpu")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--standard", action="store_true")
    variant.add_argument("--matting", action="store_true")
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--input-size", type=int, choices=(512, 1024), default=1024)
    args = parser.parse_args()
    if args.matting:
        name, arch = "BiRefNet-matting", "birefnet-matting"
    elif args.standard:
        name, arch = "BiRefNet", "birefnet"
    else:
        name, arch = "BiRefNet_lite", "birefnet-lite"
    precision = "f16" if args.f16 else "f32"
    hf = root.parent / "ggen/models/huggingface.co"
    source_dir = hf / "ZhengPeng7" / name
    directory = hf / "shiwano/birefnet-gguf" if args.matting else source_dir
    gguf = directory / f"{arch}-{precision}.gguf"
    checkpoint = source_dir / "model.safetensors"
    torch.set_num_threads(10)
    rgb = Image.open(args.image).convert("RGB")
    source = matte_source(f"ZhengPeng7/{name}")
    expected = reference(source, checkpoint, rgb, args.input_size, args.matting)
    meta = dict(
        source=sha256(source / "birefnet.py"),
        checkpoint=sha256(checkpoint),
        gguf=sha256(gguf),
        image=sha256(args.image),
        input_size=args.input_size,
        torch=torch.__version__,
    )
    output = root / "tests/reference"
    output.mkdir(exist_ok=True)
    np.savez(
        output / f"{gguf.stem}-{meta['image']}-{args.input_size}.npz",
        mask=expected,
        metadata=json.dumps(meta),
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        rgb.save(path / "input.png")
        subprocess.run(
            [
                args.cli,
                "-m",
                gguf,
                "-i",
                path / "input.png",
                "-o",
                path / "out",
                "--backend",
                args.backend,
                "--input-size",
                str(args.input_size),
                "--threads",
                "10",
            ],
            check=True,
        )
        actual = np.asarray(Image.open(path / "out/image.png"))
        mask = np.asarray(Image.open(path / "out/mask.png"))
        np.testing.assert_array_equal(actual[:, :, :3], np.asarray(rgb))
        np.testing.assert_array_equal(actual[:, :, 3], mask)
        np.testing.assert_equal(mask.shape, expected.shape)
        error = np.abs(mask.astype(np.int16) - expected)
        disagreement = np.mean((mask >= 128) != (expected >= 128))
        print(
            "alpha MAE",
            error.mean(),
            "max",
            error.max(),
            "binary disagreement",
            disagreement,
        )
        if (
            error.mean() > (0.01 if args.backend == "cpu" and not args.f16 else 0.5)
            or disagreement > 0.005
        ):
            raise AssertionError("BiRefNet mask differs from PyTorch")


if __name__ == "__main__":
    main()
