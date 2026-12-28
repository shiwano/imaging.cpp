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


def clip(image, count):
    background = np.array(Image.open(image).convert("RGB").resize((161, 113)))
    frames = np.repeat(background[None], count, axis=0)
    for i, frame in enumerate(frames):
        x = 2 * i
        frame[68:98, x : x + 32] = background[10:40, 60:92]
    return frames


def lossless_video(frames, path):
    h, w = frames.shape[1:3]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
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
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    np.testing.assert_array_equal(
        np.frombuffer(raw, np.uint8).reshape(frames.shape), frames
    )


def jitter(maps):
    diff = np.abs(np.diff(maps[:, :55], axis=0)).mean(axis=(1, 2))
    seams = np.arange(len(diff))
    overlap = (seams >= 23) & ((seams - 23) % 22 <= 8)
    print(
        f"static={diff.mean():.6g} seam={diff[overlap].mean():.6g}"
        if overlap.any()
        else f"static={diff.mean():.6g}"
    )


@torch.inference_mode()
def reference(frames, size, device, *, metric=False, streaming=False):
    channels = [48, 96, 192, 384]
    model = (
        Streaming("vits", 64, channels)
        if streaming
        else VideoDepthAnything("vits", 64, channels, metric=metric)
    )
    repo = (
        "Metric-Video-Depth-Anything-Small" if metric else "Video-Depth-Anything-Small"
    )
    filename = ("metric_" if metric else "") + "video_depth_anything_vits.pth"
    checkpoint = hf / "depth-anything" / repo / filename
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval().to(device)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if isinstance(model, Streaming):
        maps = [model.infer_video_depth_one(frames[0], size, device, fp32=True)]
        first = time.perf_counter() - start
        maps.extend(
            model.infer_video_depth_one(frame, size, device, fp32=True)
            for frame in frames[1:]
        )
        maps = np.stack(maps)
    else:
        maps, _ = model.infer_video_depth(frames, 25, size, device, fp32=True)
        first = time.perf_counter() - start
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    print(
        f"{type(model).__module__} first_ms={first * 1000:.1f} fps={len(frames) / elapsed:.2f} peak_cuda_bytes={peak}"
    )
    return maps


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("image", type=Path, nargs="?")
    source.add_argument("--redwood", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metric", action="store_true")
    mode.add_argument("--streaming", action="store_true")
    parser.add_argument("--input-size", type=int, default=98)
    args = parser.parse_args()
    if args.redwood and not args.metric:
        parser.error("--redwood requires --metric")
    torch.set_num_threads(8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = "f16" if args.f16 else "f32"
    prefix = "metric-" if args.metric else ""
    weights = (
        hf
        / f"shiwano/video-depth-anything-gguf/{prefix}video-depth-anything-small-{precision}.gguf"
    )
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    dest = (
        root
        / "tests/reference"
        / f"{prefix}vda-{args.backend}-{precision}-{args.input_size}"
    )
    dest.mkdir(parents=True, exist_ok=True)
    for count in (5,) if args.redwood else (5, 25, 55):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mkv"
            if args.redwood:
                frames = np.stack(
                    [
                        np.array(
                            Image.open(args.redwood / f"color/{i:05}.jpg").convert(
                                "RGB"
                            )
                        )
                        for i in range(count)
                    ]
                )
            else:
                frames = clip(args.image, count)
            lossless_video(frames, video)
            if args.streaming and count == 55:
                jitter(reference(frames[:5], args.input_size, device, streaming=True))
            expected = reference(frames, args.input_size, device, metric=args.metric)
            if not args.redwood:
                jitter(expected)
            if args.streaming and count == 55:
                stream = reference(frames, args.input_size, device, streaming=True)
                jitter(stream)
                print("streaming MAE vs offline", np.abs(stream - expected).mean())
            subprocess.run(
                [
                    cli,
                    "-m",
                    weights,
                    "-i",
                    video,
                    "-o",
                    tmp,
                    "--backend",
                    args.backend,
                    "--threads",
                    "10",
                    "--input-size",
                    str(args.input_size),
                ],
                check=True,
            )
            assert len(list(Path(tmp).glob("depth_*.npy"))) == count
            actual = np.stack(
                [
                    np.load(Path(tmp) / f"depth_{i}.npy").squeeze(-1)
                    for i in range(count)
                ]
            )
            assert actual.shape == expected.shape and np.all(actual >= 0)
            name = "redwood" if args.redwood else str(count)
            np.savez(dest / f"{name}.npz", expected=expected, actual=actual)
            if args.redwood:
                depth = (
                    np.stack(
                        [
                            np.array(Image.open(args.redwood / f"depth/{i:05}.png"))
                            for i in range(count)
                        ]
                    )
                    / 1000
                )
                valid = depth > 0
                for label, maps in (("reference", expected), ("gguf", actual)):
                    error = np.abs(maps[valid] - depth[valid])
                    print(
                        f"{label} MAE={error.mean():.6g} m AbsRel={(error / depth[valid]).mean():.6g}"
                    )
            delta = np.abs(actual - expected)
            print(
                f"{count} MAE={delta.mean():.6g} max={delta.max():.6g} mean_depth={expected.mean():.6g}"
            )
            if not args.redwood:
                jitter(actual)
            tolerance = 0.0005 if args.backend == "cpu" and not args.f16 else 0.02
            assert delta.mean() < tolerance * expected.mean()


if __name__ == "__main__":
    main()
