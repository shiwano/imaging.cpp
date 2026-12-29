import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

tests = Path(__file__).resolve().parent
hf = tests.parents[1] / "ggen/models/huggingface.co"
upstream = tests / "upstream/matanyone2"


def video(path, frames):
    _, h, w, _ = frames.shape
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-i",
            "-",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgr0",
            path,
        ],
        input=frames.tobytes(),
        check=True,
    )


@torch.inference_mode()
def predict(frames, mask):
    sys.path.insert(0, str(upstream))
    from matanyone2 import MatAnyone2, InferenceCore
    from omegaconf import OmegaConf
    from safetensors.torch import load_model

    directory = hf / "PeiqingYang/MatAnyone2"
    config = json.loads((directory / "config.json").read_text())
    cfg = OmegaConf.create(config["cfg"])
    cfg.model.pretrained_resnet = False
    model = MatAnyone2(cfg, single_object=config["single_object"]).eval()
    load_model(model, directory / "model.safetensors")
    core = InferenceCore(model, device="cpu")
    result = []
    for i, frame in enumerate(frames):
        x = torch.from_numpy(frame[:, :, ::-1].copy()).permute(2, 0, 1) / 255
        if i == 0:
            core.step(x, torch.from_numpy(mask).float(), [1])
            for _ in range(10):
                alpha = core.step(x, first_frame_pred=True)
        else:
            alpha = core.step(x)
        result.append(alpha[1].numpy())
    return np.stack(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--frames", type=int, default=7, choices=range(1, 31))
    args = parser.parse_args()
    torch.set_num_threads(4)
    cli = args.cli or tests.parent / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    weights = hf / "shiwano/matanyone2-gguf" / f"matanyone2-{precision}.gguf"
    dest = tests / "reference/matanyone2" / f"{args.backend}-{precision}"
    dest.mkdir(parents=True, exist_ok=True)
    size = (161, 113)
    frames = np.stack(
        [
            cv2.resize(cv2.imread(str(path)), size, interpolation=cv2.INTER_AREA)
            for path in sorted((upstream / "inputs/video/test-sample1").glob("*.jpg"))[
                : args.frames
            ]
        ]
    )
    mask = cv2.resize(
        cv2.imread(str(upstream / "inputs/mask/test-sample1.png"), 0),
        size,
        interpolation=cv2.INTER_NEAREST,
    )
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        video(path / "clip.mkv", frames)
        cv2.imwrite(str(path / "mask.png"), mask)
        subprocess.run(
            [
                cli,
                "--backend",
                args.backend,
                "--threads",
                "10",
                "-m",
                weights,
                "-i",
                path / "clip.mkv",
                "--mask",
                path / "mask.png",
                "-o",
                path,
            ],
            check=True,
        )
        actual = np.stack(
            [np.load(path / f"alpha_{i}.npy")[:, :, 0] for i in range(len(frames))]
        )
    expected = predict(frames, mask)
    np.save(dest / "reference.npy", expected)
    np.save(dest / "alpha.npy", actual)
    error = np.abs(actual - expected)
    print(
        f"{args.backend} {precision} frames={len(frames)} MAE={error.mean():.7f} max={error.max():.6f} worst_frame_mae={error.mean((1, 2)).max():.7f}"
    )
    if not (
        0 <= actual.min() <= actual.max() <= 1
        and error.mean((1, 2)).max() < (0.01 if args.f16 else 0.001)
    ):
        raise SystemExit("MatAnyone2 reference mismatch")


if __name__ == "__main__":
    main()
