import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

tests = Path(__file__).resolve().parent
models = tests.parent.parent / "ggen/models"
gguf = models / "huggingface.co/shiwano"


@torch.inference_mode()
def reference(model, image):
    h, w = image.shape[:2]
    x = torch.from_numpy(image[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    for axis, size in ((2, h), (3, w)):
        length = min(2 * size, (size // 7 + 1) * 7)
        x = torch.cat([x, x.flip(axis)], axis).narrow(axis, 0, length)
    y = model(x)[0, :, :h, :w].clamp(0, 1)
    return y.flip(0).permute(1, 2, 0).mul(255).round().byte().numpy()


def metrics(clean, image):
    def gray(bgr):
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    original, output = gray(clean), gray(image)
    boundaries, lines = [], []

    def contrast(x):
        return x[1:-1] - (x[:-2] + x[2:]) / 2

    for src, dst in ((original, output), (original.T, output.T)):
        boundaries.append(np.abs(np.diff(dst - src, axis=0)[7::8]).ravel())

        a, b = contrast(src), contrast(dst)
        mask = (np.abs(a) >= 30) & (np.abs(src[:-2] - src[2:]) <= 10)
        lines.append(np.abs(a - b)[mask])
    return {
        "psnr": peak_signal_noise_ratio(clean, image),
        "ssim": structural_similarity(clean, image, channel_axis=2),
        "block_mae": np.concatenate(boundaries).mean(),
        "line_mae": np.concatenate(lines).mean() if any(x.size for x in lines) else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, nargs="+")
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(tests / "upstream/SwinIR"))
    from models.network_swinir import SwinIR

    torch.set_num_threads(8)
    model = SwinIR(
        upscale=1,
        img_size=126,
        window_size=7,
        img_range=255,
        depths=[6] * 6,
        embed_dim=180,
        num_heads=[6] * 6,
        mlp_ratio=2,
    ).eval()
    cli = args.cli or tests.parent / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"

    def run(weights, path):
        with tempfile.TemporaryDirectory() as dest:
            subprocess.run(
                [
                    cli,
                    "-m",
                    weights,
                    "-i",
                    path,
                    "-o",
                    dest,
                    "--backend",
                    args.backend,
                    "--threads",
                    "10",
                ],
                check=True,
            )
            result = Path(dest) / "image.png"
            return cv2.imread(str(result), cv2.IMREAD_UNCHANGED)

    for quality in (10, 20, 30, 40):
        checkpoint = models / "github.com/JingyunLiang/SwinIR" / (
            f"006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg{quality}.pth"
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["params"])
        name = f"swinir-jpeg{quality}"
        weights = gguf / f"swinir-gguf/{name}-{precision}.gguf"
        if quality == 20:
            with tempfile.TemporaryDirectory() as dest:
                tiny = np.arange(2 * 14 * 3, dtype=np.uint8).reshape(2, 14, 3) * 3
                path = Path(dest) / "tiny.png"
                cv2.imwrite(str(path), tiny)
                actual = run(weights, path)
                assert actual is not None and actual.shape == tiny.shape
                assert np.abs(actual.astype(float) - reference(model, tiny)).max() <= 6
        for path in args.image:
            source = cv2.imread(str(path))
            if source is None:
                raise ValueError(path)
            clean = cv2.resize(source, (127, 91), interpolation=cv2.INTER_AREA)
            encoded = cv2.imencode(
                ".jpg", clean, [cv2.IMWRITE_JPEG_QUALITY, quality]
            )[1]
            jpeg = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            expected = reference(model, jpeg)
            out = tests / "reference" / f"{name}-{path.stem}-{args.backend}-{precision}"
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "clean.png"), clean)
            cv2.imwrite(str(out / "jpeg.png"), jpeg)
            cv2.imwrite(str(out / "reference.png"), expected)

            actual = run(weights, out / "jpeg.png")
            naf = run(gguf / "nafnet-gguf/nafnet-sidd-width32-f32.gguf", out / "jpeg.png")
            assert actual is not None and actual.shape == clean.shape
            assert naf is not None and naf.shape == clean.shape
            cv2.imwrite(str(out / "image.png"), actual)
            cv2.imwrite(str(out / "nafnet.png"), naf)
            for label, image in (("jpeg", jpeg), ("swinir", actual), ("nafnet", naf)):
                scores = metrics(clean, image)
                values = [f"{v:.5f}" if v is not None else "-" for v in scores.values()]
                print(path.stem, quality, label, *values)
            diff = np.abs(actual.astype(float) - expected)
            edge = np.maximum(diff[6::7].mean(), diff[:, 6::7].mean())
            print("reference", diff.mean(), diff.max(), edge, flush=True)
            assert diff.mean() < 0.5 and edge < 0.5 and diff.max() <= 6


if __name__ == "__main__":
    main()
