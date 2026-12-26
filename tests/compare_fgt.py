import argparse
import importlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image


def check_pipeline(cli, gguf, raft, backend, model):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clip = root / "frame.mkv"
        out = root / "result"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=white:size=120x48",
                "-frames:v",
                "1",
                "-c:v",
                "ffv1",
                clip,
            ],
            check=True,
        )
        Image.new("L", (120, 48), 255).save(root / "mask-0.png")
        command = [
            cli,
            "-m",
            gguf,
            "--flow-model",
            raft,
            "--backend",
            backend,
            "-i",
            clip,
            "--mask",
            root,
            "-o",
            out,
        ]
        subprocess.run(command, check=True)
        with torch.no_grad():
            rgb = torch.zeros(1, 1, 3, 48, 120)
            y = model(rgb, rgb[:, :, :2], torch.ones_like(rgb[:, :, :1]))
        expected = ((y[0].permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8)
        with Image.open(out / "frame-0.png") as frame:
            diff = np.abs(np.asarray(frame, dtype=float) - expected)
        print("video.inpaint RGB8", diff.mean(), diff.max())
        if not (diff.mean() < 1 and diff.max() < 8):
            raise AssertionError("single-frame completion differs from PyTorch")
        protected = out / "frame-0.png"
        protected.write_bytes(b"existing")
        result = subprocess.run(command, capture_output=True)
        if not result.returncode or protected.read_bytes() != b"existing":
            raise AssertionError("existing output overwritten")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("tests/upstream/FGT"))
    parser.add_argument("--cli", type=Path)
    parser.add_argument(
        "--models", type=Path, default=Path("../ggen/models/huggingface.co")
    )
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    sys.path.extend(str(args.source / d) for d in ("", "FGT", "LAFC"))
    directory = args.models / "hitachinsk/FGT"
    precision = "f16" if args.f16 else "f32"
    gguf = args.models / f"shiwano/fgt-gguf/fgt-lafc-{precision}.gguf"
    trace = Path("build", args.backend, "test-trace").resolve()
    if args.cli:
        trace = args.cli.resolve().with_name("test-trace" + args.cli.suffix)
    torch.manual_seed(1)
    torch.set_num_threads(4)
    for name, frames in [("lafc", 0), ("fgt", 3)]:
        config = yaml.full_load((directory / f"{name.upper()}_config.yaml").read_text())
        module = importlib.import_module(f"{name.upper()}.models.{config['model']}")
        model = module.Model(config).eval()
        state = torch.load(
            directory / f"{name}.pth.tar", map_location="cpu", weights_only=True
        )
        model.load_state_dict(state["model_state_dict"])
        x = torch.rand(3, 6 if frames else 3, 48, 120)
        with torch.no_grad():
            if frames:
                expected = model(x[None, :, :3], x[None, :, 4:], x[None, :, 3:4])
            else:
                y = x.transpose(0, 1)[None]
                expected = model(y[:, :2], y[:, 2:])[0]
        with tempfile.TemporaryDirectory() as tmp:
            x.numpy().tofile(Path(tmp, "x"))
            subprocess.run(
                [trace, gguf.resolve(), args.backend, "120", "48", str(frames), "x"],
                cwd=tmp,
                check=True,
            )
            actual = np.fromfile(Path(tmp, "inpaint.f32"), np.float32)
        delta = np.abs(expected.numpy().ravel() - actual)
        print(name, precision, delta.mean(), delta.max())
        if not (delta.mean() < 0.002 and delta.max() < 0.02):
            raise AssertionError(f"{name} output differs from PyTorch")
        if frames:
            cli = args.cli or trace.with_name("imaging-cli" + trace.suffix)
            raft = args.models / f"shiwano/raft-gguf/raft-small-{precision}.gguf"
            check_pipeline(cli, gguf, raft, args.backend, model)


if __name__ == "__main__":
    main()
