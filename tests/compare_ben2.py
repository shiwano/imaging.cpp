import argparse
import hashlib
import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co/PramaLLC/BEN2"
source = root / "build/research/matte/BEN2/BEN2.py"
source_hash = "16e6132faefc112ea97072b93df40c847a33aad7c04a2e578b417e9ebb6094a7"


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@torch.no_grad()
def reference(rgb, size, checkpoint, refine):
    if sha256(source) != source_hash:
        raise ValueError(f"Unexpected BEN2 reference revision: {source}")
    spec = importlib.util.spec_from_file_location("BEN2", source)
    if spec is None or spec.loader is None:
        raise ImportError(source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.BEN_Base().eval()
    model.load_state_dict(load_file(checkpoint))
    image = rgb.resize((size, size), Image.Resampling.LANCZOS)
    prediction = model(module.img_transform32(image).unsqueeze(0))
    if refine:
        mask = module.transforms.ToPILImage()(prediction.squeeze())
        front = module.refine_foreground_process(rgb, mask)
        return np.asarray(mask.resize(rgb.size)), np.asarray(front)
    return module.postprocess_image(prediction, [rgb.height, rgb.width]), np.asarray(
        rgb
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--cli", type=Path, default=root / "build/cpu/imaging-cli")
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--input-size", type=int, choices=(512, 1024), default=1024)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--refine-foreground", action="store_true")
    args = parser.parse_args()
    precision = "f16" if args.f16 else "f32"
    torch.set_num_threads(10)
    rgb = Image.open(args.image).convert("RGB")
    checkpoint = models / "model.safetensors"
    gguf = models / f"ben2-base-{precision}.gguf"
    expected, front = reference(
        rgb, args.input_size, checkpoint, args.refine_foreground
    )
    metadata = dict(
        source=source_hash,
        checkpoint=sha256(checkpoint),
        gguf=sha256(gguf),
        refine_foreground=args.refine_foreground,
        image=sha256(args.image),
        input_size=args.input_size,
        torch=torch.__version__,
    )
    directory = root / "tests/reference"
    directory.mkdir(exist_ok=True)
    suffix = "-refined" if args.refine_foreground else ""
    target = (
        directory / f"{gguf.stem}{suffix}-{metadata['image']}-{args.input_size}.npz"
    )
    np.savez(target, mask=expected, rgb=front, metadata=json.dumps(metadata))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        rgba = np.zeros((rgb.height, rgb.width, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.asarray(rgb)
        Image.fromarray(rgba).save(path / "input.png")
        command = [
            args.cli,
            "-m",
            gguf,
            "-i",
            path / "input.png",
            "-o",
            path / "result",
            "--backend",
            args.backend,
            "--device",
            str(args.device),
            "--threads",
            "10",
        ]
        if args.refine_foreground:
            command.append("--refine-foreground")
        if args.input_size != 1024:
            command += ["--input-size", str(args.input_size)]
        subprocess.run(command, check=True)
        actual = np.asarray(Image.open(path / "result/image.png"))
        mask = np.asarray(Image.open(path / "result/mask.png"))
        np.testing.assert_equal(actual.shape, rgba.shape)
        strict = args.backend == "cpu" and not args.f16
        if args.refine_foreground:
            rgb_error = np.abs(actual[:, :, :3].astype(np.int16) - front)
            visible = (
                np.abs(
                    actual[:, :, :3].astype(np.float32) * mask[:, :, None]
                    - front.astype(np.float32) * expected[:, :, None]
                )
                / 255
            )
            print(
                "foreground MAE",
                rgb_error.mean(),
                "max",
                rgb_error.max(),
                "premultiplied MAE",
                visible.mean(),
                "max",
                visible.max(),
            )
            if visible.mean() > (0.01 if strict else 0.5):
                raise AssertionError("BEN2 premultiplied RGB differs from PyTorch")
            if rgb_error.mean() > (0.01 if strict else 0.5):
                raise AssertionError("BEN2 foreground differs from PyTorch")
        else:
            np.testing.assert_array_equal(actual[:, :, :3], front)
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
        if error.mean() > (0.01 if strict else 0.5) or disagreement > 0.005:
            raise AssertionError("BEN2 mask differs from PyTorch")


if __name__ == "__main__":
    main()
