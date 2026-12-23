import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

root = Path(__file__).resolve().parents[1]
hf = root.parent / "ggen/models/huggingface.co"
sys.path.insert(0, str(root / "tests/upstream/vda"))
from video_depth_anything.video_depth import VideoDepthAnything
from video_depth_anything.video_depth_stream import VideoDepthAnything as Streaming


def clip(image, count, path):
    background = np.array(Image.open(image).convert("RGB").resize((161, 113)))
    frames = np.repeat(background[None], count, axis=0)
    for i, frame in enumerate(frames):
        x = 2 * i
        frame[68:98, x:x + 32] = background[10:40, 60:92]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "161x113",
         "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgr0", path],
        input=frames.tobytes(), check=True,
    )
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", path, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    )
    np.testing.assert_array_equal(np.frombuffer(raw, np.uint8).reshape(frames.shape), frames)
    return frames


def jitter(maps):
    diff = np.abs(np.diff(maps[:, :55], axis=0)).mean(axis=(1, 2))
    seams = np.arange(len(diff))
    overlap = (seams >= 23) & ((seams - 23) % 22 <= 8)
    print(f"static={diff.mean():.6g} seam={diff[overlap].mean():.6g}" if overlap.any()
          else f"static={diff.mean():.6g}")


@torch.inference_mode()
def reference(cls, frames, size, device):
    model = cls("vits", 64, [48, 96, 192, 384])
    checkpoint = hf / "depth-anything/Video-Depth-Anything-Small/video_depth_anything_vits.pth"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval().to(device)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if cls is Streaming:
        maps = [model.infer_video_depth_one(frames[0], size, device, fp32=True)]
        first = time.perf_counter() - start
        maps.extend(model.infer_video_depth_one(frame, size, device, fp32=True) for frame in frames[1:])
        maps = np.stack(maps)
    else:
        maps, _ = model.infer_video_depth(frames, 25, size, device, fp32=True)
        first = time.perf_counter() - start
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    print(f"{cls.__module__} first_ms={first*1000:.1f} fps={len(frames)/elapsed:.2f} peak_cuda_bytes={peak}")
    jitter(maps)
    return maps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--input-size", type=int, default=98)
    args = parser.parse_args()
    torch.set_num_threads(8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = "f16" if args.f16 else "f32"
    weights = hf / f"shiwano/video-depth-anything-gguf/video-depth-anything-small-{precision}.gguf"
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    dest = root / "tests/reference" / f"vda-{args.backend}-{precision}-{args.input_size}"
    dest.mkdir(parents=True, exist_ok=True)
    for count in (5, 25, 55):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mkv"
            frames = clip(args.image, count, video)
            if args.streaming and count == 55:
                reference(Streaming, frames[:5], args.input_size, device)
            expected = reference(VideoDepthAnything, frames, args.input_size, device)
            if args.streaming and count == 55:
                stream = reference(Streaming, frames, args.input_size, device)
                print("streaming MAE vs offline", np.abs(stream - expected).mean())
            subprocess.run([cli, "-m", weights, "-i", video, "-o", tmp, "--backend", args.backend,
                            "--threads", "10", "--input-size", str(args.input_size)], check=True)
            assert len(list(Path(tmp).glob("depth_*.npy"))) == count
            actual = np.stack([np.load(Path(tmp) / f"depth_{i}.npy").squeeze(-1) for i in range(count)])
            assert actual.shape == expected.shape and np.all(actual >= 0)
            np.savez(dest / f"{count}.npz", expected=expected, actual=actual)
            delta = np.abs(actual - expected)
            print(f"{count} MAE={delta.mean():.6g} max={delta.max():.6g} mean_depth={expected.mean():.6g}")
            jitter(actual)
            tolerance = 0.0005 if args.backend == "cpu" and not args.f16 else 0.02
            assert delta.mean() < tolerance * expected.mean()


if __name__ == "__main__":
    main()
