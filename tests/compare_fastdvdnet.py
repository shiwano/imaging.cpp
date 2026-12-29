import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

tests = Path(__file__).resolve().parent
models = tests.parents[1] / "ggen/models"
hf = models / "huggingface.co/shiwano"


def load_model():
    sys.path.insert(0, str(tests / "upstream/fastdvdnet"))
    from models import FastDVDnet

    checkpoint = models / "github.com/m-tassano/fastdvdnet/model_clipped_noise.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = FastDVDnet().eval()
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return model


@torch.inference_mode()
def predict(model, noisy, sigma):
    from fastdvdnet import temp_denoise

    frames = torch.from_numpy(noisy).permute(0, 3, 1, 2) / 255
    noise = torch.full_like(frames[:1, :1], sigma / 255)
    indices = np.pad(np.arange(len(frames)), 2, mode="reflect")
    output = []
    for i in range(len(frames)):
        clip = frames[indices[i : i + 5]].flatten(0, 1)[None]
        output.append(temp_denoise(model, clip, noise))
    return (torch.cat(output).permute(0, 2, 3, 1) * 255).round().numpy()


def metrics(clean, restored):
    from skimage.metrics import structural_similarity

    error = restored.astype(float) - clean
    psnr = 10 * np.log10(255**2 / (error**2).mean())
    ssim = np.mean(
        [
            structural_similarity(a, b, channel_axis=-1, data_range=255)
            for a, b in zip(clean, restored)
        ]
    )
    gradient = np.mean([np.abs(np.diff(error, axis=i)).mean() for i in (1, 2)])
    flicker = np.abs(error[1:, :, :-1] - error[:-1, :, 1:]).mean()
    print(f"{psnr=:.3f} {ssim=:.5f} {gradient=:.3f} {flicker=:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--quality", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cli = args.cli or tests.parent / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    weights = hf / "fastdvdnet-gguf" / f"fastdvdnet-{precision}.gguf"
    command = [cli, "--backend", args.backend, "--threads", "10"]
    reference = load_model()
    w, h, count, sigma = 161, 113, 7, 25
    source = np.asarray(Image.open(args.image).convert("RGB").resize((w + count, h)))
    clean = np.stack([source[:, i : i + w] for i in range(count)])
    noise = np.random.default_rng(42).normal(0, sigma, clean.shape)
    noisy = (clean + noise).round().clip(0, 255).astype(np.uint8)
    dest = tests / "reference/fastdvdnet" / f"{args.backend}-{precision}"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        tile = noisy[:1, :17].repeat(5, axis=2)
        for clip in (tile, noisy[:1], noisy[:2], noisy[:4], noisy):
            n, rows, cols, _ = clip.shape
            video = path / f"{n}-{cols}.mkv"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{cols}x{rows}", "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgr0", video,
                ],
                input=clip.tobytes(),
                check=True,
            )
            out = video.with_suffix("")
            subprocess.run(
                [*command, "-m", weights, "-i", video, "-o", out, "--noise-sigma", str(sigma)],
                check=True,
            )
            actual = np.stack([np.asarray(Image.open(out / f"frame-{i}.png")) for i in range(n)])
            if n == 2:
                (out / "frame-0.png").unlink()
                retry = subprocess.run(
                    [*command, "-m", weights, "-i", video, "-o", out],
                    capture_output=True,
                )
                assert retry.returncode and b"output exists" in retry.stderr
                assert not (out / "frame-0.png").exists()
            expected = predict(reference, clip, sigma)
            error = np.abs(actual - expected)
            print(f"{cols}x{rows} {n} frames: MAE {error.mean():.6f}, max {error.max()}")
            if error.max() > 2 or error.mean() > (0.15 if args.f16 else 0.05):
                raise AssertionError("FastDVDnet RGB8 mismatch")
        np.savez(dest / "comparison.npz", expected=expected, actual=actual, noisy=noisy, clean=clean)
        if args.quality:
            for name, frames in (("noisy", noisy), ("fastdvdnet", actual)):
                print(name, end=" ")
                metrics(clean, frames)
            for width in (32, 64):
                model = hf / "nafnet-gguf" / f"nafnet-sidd-width{width}-f32.gguf"
                restored = []
                for i, frame in enumerate(noisy):
                    image = path / f"{i}.png"
                    Image.fromarray(frame).save(image)
                    output = path / f"naf-{width}-{i}"
                    subprocess.run([*command, "-m", model, "-i", image, "-o", output], check=True)
                    restored.append(np.asarray(Image.open(output / "image.png")))
                print(f"SIDD width{width}", end=" ")
                metrics(clean, np.stack(restored))


if __name__ == "__main__":
    main()
