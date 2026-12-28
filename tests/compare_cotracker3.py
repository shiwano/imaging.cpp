import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

tests = Path(__file__).resolve().parent
hf = tests.parents[1] / "ggen/models/huggingface.co"
reference = tests / "reference/cotracker3"
upstream = tests / "upstream/co-tracker"
cases = {
    "occlusion": (320, 192, 25, [(40, 96), (15, 21)]),
    "apple": (321, 193, 10, [(160, 96), (110, 85), (150, 130), (53, 100)]),
}


def occlusion():
    rng = np.random.default_rng(42)

    def texture(h, w):
        rgb = rng.integers(0, 256, (h // 4, w // 4, 3), dtype=np.uint8)
        return rgb.repeat(4, 0).repeat(4, 1)

    video = np.stack([texture(192, 320) // 3] * 25)
    patch = texture(40, 40)
    for t, frame in enumerate(video):
        x = 40 + 10 * t
        frame[76:116, x - 20 : x + 20] = patch
    video[:, :, 120:200] = 110
    return video.tobytes()


def generate():
    sys.path.insert(0, str(upstream))
    import torch
    from cotracker.predictor import CoTrackerPredictor

    reference.mkdir(parents=True, exist_ok=True)
    predictor = CoTrackerPredictor(str(hf / "facebook/cotracker3/scaled_offline.pth"))
    for name, (w, h, frames, queries) in cases.items():
        clip = reference / f"{name}.mkv"
        encode = ["ffmpeg", "-v", "error", "-y"]
        if name == "occlusion":
            encode += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-"]
        else:
            encode += ["-i", upstream / "assets/apple.mp4", "-s", f"{w}x{h}"]
        encode += ["-frames:v", str(frames), "-c:v", "ffv1", "-pix_fmt", "bgr0", clip]
        subprocess.run(encode, input=occlusion() if name == "occlusion" else None, check=True)
        decode = ["ffmpeg", "-v", "error", "-i", clip, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
        video = np.frombuffer(subprocess.check_output(decode), np.uint8).reshape(frames, h, w, 3)
        points = torch.tensor([[[0, x, y] for x, y in queries]], dtype=torch.float32)
        rgb = torch.tensor(video).float().permute(0, 3, 1, 2)[None]
        xy, visible = predictor(rgb, queries=points)
        tracks = torch.cat([xy, visible[..., None]], -1)[0].numpy()
        np.save(reference / f"{name}.npy", tracks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    if args.generate:
        generate()
        return
    cli = args.cli or tests.parent / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    model = hf / f"shiwano/cotracker3-gguf/cotracker3-offline-{precision}.gguf"
    for name, (_, _, frames, queries) in cases.items():
        with tempfile.TemporaryDirectory() as directory:
            command = [cli, "-m", model, "--backend", args.backend, "-o", directory]
            command += ["-i", reference / f"{name}.mkv", "--threads", "10"]
            for x, y in queries:
                command.extend(["--point", f"{x},{y}"])
            subprocess.run(command, check=True)
            actual = np.load(Path(directory) / "point_tracks.npy")
        expected = np.load(reference / f"{name}.npy")
        assert actual.shape == expected.shape == (frames, len(queries), 3)
        assert np.array_equal(actual[0], [[x, y, 1] for x, y in queries])
        errors = np.linalg.norm(actual[1:, :, :2] - expected[1:, :, :2], axis=-1)
        mismatch = np.sum(actual[:, :, 2] != expected[:, :, 2])
        print(name, args.backend, precision, "EPE", errors.mean(), "max", errors.max(), "visibility mismatches", mismatch)
        assert errors.mean() < 0.1 and errors.max() < 0.5 and mismatch == 0


if __name__ == "__main__":
    main()
