import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from references import upstream

sys.path.insert(0, str(upstream / "da3/src"))

from depth_anything_3.model.cam_dec import CameraDec
from depth_anything_3.model.dinov2.dinov2 import DinoV2
from depth_anything_3.model.dualdpt import DualDPT
from depth_anything_3.model.utils.transform import pose_encoding_to_extri_intri
from safetensors.torch import load_file


def load(directory):
    config = json.loads((directory / "config.json").read_text())["config"]
    weights = load_file(directory / "model.safetensors")

    def module(cls, key, prefix):
        args = {k: v for k, v in config[key].items() if k != "__object__"}
        model = cls(**args)
        missing, extra = model.load_state_dict(
            {
                k.removeprefix(prefix): v
                for k, v in weights.items()
                if k.startswith(prefix)
            },
            strict=False,
        )
        assert not extra and all("_aux" in k for k in missing)
        return model.eval()

    return (
        module(DinoV2, "net", "model.backbone."),
        module(DualDPT, "head", "model.head."),
        module(CameraDec, "cam_dec", "model.cam_dec."),
    )


@torch.inference_mode()
def reference(models, rgb, size):
    backbone, head, camera = models
    height, width = rgb.shape[:2]
    scale = size / max(height, width)
    w, h = round(width * scale), round(height * scale)
    for a, b in [(w, h), ((w + 7) // 14 * 14, (h + 7) // 14 * 14)]:
        mode = (
            cv2.INTER_CUBIC if a > rgb.shape[1] or b > rgb.shape[0] else cv2.INTER_AREA
        )
        rgb = cv2.resize(rgb, (a, b), interpolation=mode)
    input_height, input_width = rgb.shape[:2]
    x = torch.tensor(rgb).float() / 255
    x = (x - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    feats, _ = backbone(x.permute(2, 0, 1)[None, None])
    out = head(feats, input_height, input_width, patch_start_idx=0)
    _, k = pose_encoding_to_extri_intri(
        camera(feats[-1][1]), (input_height, input_width)
    )
    k = k[0, 0].numpy()
    k[0] *= width / input_width
    k[1] *= height / input_height

    def resize(t):
        return F.interpolate(t, (height, width), mode="bilinear")[0, 0].numpy()

    return resize(out.depth), resize(out.depth_conf), k


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--input-size", type=int, default=504)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2] / "ggen/models/huggingface.co"
    torch.set_num_threads(6)
    for size in ("small", "base"):
        models = load(root / "depth-anything" / f"DA3-{size.upper()}")
        for image in args.images:
            pixels = cv2.imread(
                str(image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
            )
            if pixels is None:
                raise ValueError(f"Cannot read {image}")
            z, conf, k = reference(
                models, cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB), args.input_size
            )
            for dtype in ("f32", "f16"):
                model = (
                    root
                    / "shiwano/depth-anything-gguf"
                    / f"depth-anything-3-{size}-{dtype}.gguf"
                )
                with tempfile.TemporaryDirectory() as directory:
                    d = Path(directory)
                    source = d / "input.png"
                    if not cv2.imwrite(str(source), pixels):
                        raise OSError(f"Cannot write {source}")
                    subprocess.run(
                        [
                            args.cli,
                            "-m",
                            model,
                            "-i",
                            source,
                            "-o",
                            d,
                            "--input-size",
                            str(args.input_size),
                            "--backend",
                            args.backend,
                        ],
                        check=True,
                    )
                    depth = np.load(d / "depth.npy").squeeze(axis=-1)
                    confidence = np.load(d / "confidence.npy").squeeze(axis=-1)
                    points = np.load(d / "points.npy")
                    intr = np.array(json.loads((d / "intrinsics.json").read_text()))
                    y, x = np.indices(z.shape)
                    np.testing.assert_allclose(points[..., 2], depth)
                    for i, coord in enumerate((x, y)):
                        np.testing.assert_allclose(
                            points[..., i],
                            (coord + 0.5 - intr[i, 2]) * depth / intr[i, i],
                            rtol=1e-5,
                        )
                    errors = {
                        "depth": np.mean(abs(depth / z - 1)),
                        "confidence": np.mean(abs(confidence / conf - 1)),
                        "fx": abs(intr[0, 0] / k[0, 0] - 1),
                        "fy": abs(intr[1, 1] / k[1, 1] - 1),
                    }
                    fov = np.degrees(
                        2
                        * np.arctan(z.shape[1] / (2 * np.array([intr[0, 0], k[0, 0]])))
                    )
                    delta = abs(fov[0] - fov[1])
                    metrics = " ".join(
                        f"{key}={value:.3%}" for key, value in errors.items()
                    )
                    print(
                        size,
                        image,
                        dtype,
                        metrics,
                        f"horizontal FoV={delta:.4f}°",
                        flush=True,
                    )
                    assert all(value < 0.02 for value in errors.values()) and delta < 1


if __name__ == "__main__":
    main()
