import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageFilter

tests = Path(__file__).resolve().parent
root = tests.parent
hf = root.parent / "ggen/models/huggingface.co"


def reference():
    sys.path.insert(0, str(tests / "upstream/IQA-PyTorch"))
    # A source checkout lacks generated version metadata. Only GFIQA uses face alignment.
    stubs = {
        "pyiqa.version": SimpleNamespace(__version__="dev"),
        "facexlib.utils.face_restoration_helper": SimpleNamespace(FaceRestoreHelper=None),
    }
    with patch.dict(sys.modules, stubs):
        from pyiqa.archs.topiq_arch import CFANet

    model = CFANet(use_ref=False, backbone_pretrain=False, pretrained=False)
    path = hf / "chaofengc/IQA-PyTorch-Weights/cfanet_nr_koniq_res50-9a73138b.pth"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["params"])
    return model.eval()


def degraded_inputs(path, out):
    rgb = Image.open(path).convert("RGB").resize((321, 213))
    noise = np.random.default_rng(42).standard_normal(np.asarray(rgb).shape)
    images = {"base": rgb}
    for radius in (1, 2, 4):
        images[f"blur{radius}"] = rgb.filter(ImageFilter.GaussianBlur(radius))
        noisy = np.clip(np.asarray(rgb) + noise * radius * 8, 0, 255)
        images[f"noise{radius}"] = Image.fromarray(noisy.astype(np.uint8))
    for name, image in images.items():
        target = out / f"{path.stem}-{name}.png"
        image.save(target)
        yield target
    for quality in (70, 30, 10):
        target = out / f"{path.stem}-jpeg{quality}.jpg"
        rgb.save(target, quality=quality)
        yield target


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, nargs="+")
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--degradations", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    model = reference()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    weights = hf / f"shiwano/topiq-gguf/topiq-nr-{precision}.gguf"
    out = tests / "reference" / f"topiq-{args.backend}-{precision}"
    out.mkdir(parents=True, exist_ok=True)
    paths = list(args.image)
    if args.degradations:
        for path in args.image:
            paths.extend(degraded_inputs(path, out))
    scores = []
    for path in paths:
        rgb = Image.open(path).convert("RGB")
        x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255
        expected = model(x[None]).item()
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "input.png"
            rgb.save(image)
            subprocess.run(
                [
                    cli,
                    "-m",
                    weights,
                    "-i",
                    image,
                    "-o",
                    directory,
                    "--backend",
                    args.backend,
                    "--threads",
                    "10",
                ],
                check=True,
            )
            score = np.load(Path(directory) / "score.npy")
        assert score.shape == (1,) and score.dtype == np.float32
        error = abs(score.item() - expected)
        scores.append((expected, score.item()))
        metrics = dict(reference=expected, score=score.item(), error=error)
        print(path.name, metrics, flush=True)
        (out / f"{path.stem}.json").write_text(json.dumps(metrics) + "\n")
        assert error < (0.002 if args.f16 or args.backend != "cpu" else 1e-4)
    if len(scores) > 1:
        reference_order, actual_order = np.argsort(scores, axis=0, stable=True).T
        print("changed ranks:", np.count_nonzero(reference_order != actual_order))


if __name__ == "__main__":
    main()
