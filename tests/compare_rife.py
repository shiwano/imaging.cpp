import argparse
import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from PIL import Image

root = Path(__file__).resolve().parents[1]
hf = root.parent / "ggen/models/huggingface.co"
checkpoint = hf / "hzwer/RIFE/RIFEv4.26_0921"


def reference():
    sys.path[:0] = [str(root / "tests/upstream/rife"), str(checkpoint)]
    from IFNet_HDv3 import IFNet

    model = IFNet()
    state = torch.load(checkpoint / "flownet.pkl", map_location="cpu", weights_only=True)
    model.load_state_dict({k: state["module." + k] for k in model.state_dict()})
    return model.eval()


@torch.inference_mode()
def predict(model, pair):
    h, w = pair.shape[1:3]
    x = torch.from_numpy(pair.copy()).permute(0, 3, 1, 2).reshape(1, 6, h, w) / 255
    x = torch.nn.functional.pad(x, (0, -w % 128, 0, -h % 128))
    rgb = model(x, timestep=0.5, scale_list=[16, 8, 4, 2, 1])[2][-1]
    return (rgb[0, :, :h, :w].permute(1, 2, 0) * 255).round().byte().numpy()


def encode(path, frames, rate):
    _, h, w, _ = frames.shape
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{w}x{h}", "-framerate", rate, "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgr0", path],
        input=frames.tobytes(), check=True,
    )


def decode(path, rate, count):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "frame=pts,duration:stream=width,height,time_base,duration_ts", "-of", "json", path,
    ]))
    stream = info["streams"][0]
    tick = Fraction(stream["time_base"])
    assert tick * stream["duration_ts"] == count / rate
    assert len(info["frames"]) == count
    for i, frame in enumerate(info["frames"]):
        assert frame["pts"] * tick == i / rate
        assert frame["duration"] * tick == 1 / rate
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path, "-fps_mode", "passthrough",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    return np.frombuffer(data, np.uint8).reshape(count, stream["height"], stream["width"], 3)


def check_timing(command, path):
    source = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=96x64:r=30"]
    subprocess.run([*source, "-vf", "setpts=PTS+1", "-frames:v", "3",
                    "-c:v", "ffv1", path / "offset.mkv"], check=True)
    subprocess.run([*command, "-i", path / "offset.mkv", "-o", path / "offset"], check=True)
    decode(path / "offset/video.avi", Fraction(60), 6)
    subprocess.run([*source, "-frames:v", "1", "-c:v", "png", path / "single.mov"], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", path / "single.mov",
                    "-c", "copy", path / "rotated.mov"], check=True)
    subprocess.run([*command, "-i", path / "rotated.mov", "-o", path / "rotated"], check=True)
    rotated = decode(path / "rotated/video.avi", Fraction(60), 2)
    assert rotated.shape == (2, 96, 64, 3) and np.array_equal(rotated[0], rotated[1])


def psnr(a, b):
    mse = np.mean((a.astype(float) - b) ** 2)
    return 10 * np.log10(255**2 / mse) if mse else float("inf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    model = reference()
    precision = "f16" if args.f16 else "f32"
    weights = hf / "shiwano/rife-gguf" / f"rife-{precision}.gguf"
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    command = [cli, "--backend", args.backend, "--threads", "10", "-m", weights]
    directory = root / "tests/reference" / f"{weights.stem}-{args.backend}"
    directory.mkdir(parents=True, exist_ok=True)
    image = Image.open(args.image).convert("RGB").resize((319, 143))
    images = []
    for i in range(9):
        offset = max(0, i - 2) * 10
        frame = image.crop((offset, 0, offset + 255, 143))
        if i >= 4:
            left = (i - 4) * 46
            frame.paste((235, 40, 72), (left, 26, left + 50, 120))
        images.append(np.asarray(frame))
    rate = Fraction(24000, 1001)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        if not args.f16 and args.backend == "cpu":
            check_timing(command, path)
        encode(path / "full.avi", np.stack(images), "48000/1001")
        full = decode(path / "full.avi", 2 * rate, 9)
        clip = path / "test's clip.avi"
        encode(clip, full[::2], "24000/1001")
        even = decode(clip, rate, 5)
        subprocess.run([*command, "-i", clip, "-o", path], check=True)
        output = decode(path / "video.avi", 2 * rate, 10)
        assert np.array_equal(output[::2], even) and np.array_equal(output[-1], even[-1])
        subprocess.run([*command, "-i", clip, "--cut", "2", "--cut", "4", "-o", path / "cut"], check=True)
        cut = decode(path / "cut/video.avi", 2 * rate, 10)
        expected = output.copy()
        expected[[3, 7]] = even[[1, 3]]
        assert np.array_equal(cut, expected)
        for i, case in enumerate(("static", "pan", "occlusion", "fast")):
            ref = predict(model, even[i:i + 2])
            result = output[2 * i + 1]
            target = full[2 * i + 1]
            diff = np.abs(ref.astype(float) - result)
            print(case, f"PSNR={psnr(result, target):.4f} reference={psnr(ref, target):.4f}",
                  f"MAE={diff.mean():.6f} max={diff.max():.0f}")
            Image.fromarray(result).save(directory / f"{case}.png")
            Image.fromarray(ref).save(directory / f"{case}-reference.png")
            assert diff.mean() < (0.25 if args.f16 or args.backend != "cpu" else 0.01)

        video = root / "tests/upstream/sam2/demo/data/gallery/01_dog.mp4"
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", video, "-frames:v", "9", "-s", "256x144",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ])
        frames = np.frombuffer(raw, np.uint8).reshape(9, 144, 256, 3)
        encode(path / "dog.avi", frames[::2], "15000/1001")
        subprocess.run([*command, "-i", path / "dog.avi", "-o", path / "dog"], check=True)
        restored = decode(path / "dog/video.avi", Fraction(30000, 1001), 10)[1:-1:2]
        reference_frames = np.stack([predict(model, frames[i:i + 3:2]) for i in range(0, 8, 2)])
        target = frames[1::2]
        diff = np.abs(reference_frames.astype(float) - restored)
        print(f"dog PSNR={psnr(restored, target):.4f} reference={psnr(reference_frames, target):.4f}",
              f"MAE={diff.mean():.6f} max={diff.max():.0f}")
        assert diff.mean() < 0.25
        assert abs(psnr(restored, target) - psnr(reference_frames, target)) < 0.1


if __name__ == "__main__":
    main()
