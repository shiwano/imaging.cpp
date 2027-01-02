import argparse
import subprocess
import tempfile
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models"
hf = models / "huggingface.co"
sr = hf / "shiwano/realesrgan-gguf"
cases = {
    **{f"swinir-jpeg{q}": hf / "shiwano/swinir-gguf" for q in (10, 20, 30, 40)},
    "git-base-coco": hf / "shiwano/git-gguf",
    "git-base-vatex": hf / "shiwano/git-gguf",
    "topiq-nr": hf / "shiwano/topiq-gguf",
    "ddcolor-tiny": hf / "shiwano/ddcolor-gguf",
    "rtmpose-m-256": hf / "shiwano/rtmpose-gguf",
    "rtmw-l-384": hf / "shiwano/rtmw-gguf",
    "dwpose-l-384": hf / "shiwano/dwpose-gguf",
    "mediapipe-face-landmarker": hf / "shiwano/mediapipe-face-landmarker-gguf",
    "yunet": hf / "shiwano/yunet-gguf",
    "videomae-base-kinetics": hf / "shiwano/videomae-gguf",
    "cotracker3-offline": hf / "shiwano/cotracker3-gguf",
    "videoprism-lvt-base": hf / "shiwano/videoprism-gguf",
    "metric-video-depth-anything-small": hf / "shiwano/video-depth-anything-gguf",
    "video-depth-anything-small": hf / "shiwano/video-depth-anything-gguf",
    "fgt-lafc": hf / "shiwano/fgt-gguf",
    "sea-raft-s": hf / "shiwano/sea-raft-gguf",
    "sea-raft-m": hf / "shiwano/sea-raft-gguf",
    "raft-small": hf / "shiwano/raft-gguf",
    "rife": hf / "shiwano/rife-gguf",
    "transnetv2": hf / "shiwano/transnetv2-gguf",
    "moge-2-vitl-normal": hf / "microsoft/moge-2-vitl-normal",
    "moge-3-vitl": hf / "microsoft/moge-3-vitl",
    "depth-anything-3-small-video": hf / "shiwano/depth-anything-gguf",
    "depth-anything-3-small": hf / "shiwano/depth-anything-gguf",
    "depth-anything-3-base": hf / "shiwano/depth-anything-gguf",
    "birefnet-lite": hf / "ZhengPeng7/BiRefNet_lite",
    "birefnet-matting": hf / "shiwano/birefnet-gguf",
    "birefnet": hf / "ZhengPeng7/BiRefNet",
    "sam2.1-hiera-tiny-video": hf / "shiwano/sam2-gguf",
    "sam2.1-hiera-tiny": hf / "shiwano/sam2-gguf",
    "sam3": hf / "shiwano/sam3-gguf",
    "sam3.1-video": hf / "shiwano/sam3-gguf",
    "sam3.1": hf / "shiwano/sam3-gguf",
    "sam-vit-base": hf / "facebook/sam-vit-base",
    "big-lama": hf / "smartywu/big-lama",
    "dinov2-small": hf / "shiwano/dinov2-gguf",
    "siglip2-base-patch16-256": hf / "google/siglip2-base-patch16-256",
    "vitmatte-small-composition-1k": hf / "shiwano/vitmatte-gguf",
    "ben2-base": hf / "PramaLLC/BEN2",
    "matanyone2": hf / "shiwano/matanyone2-gguf",
    "fastdvdnet": hf / "shiwano/fastdvdnet-gguf",
    "nafnet-sidd-width32": hf / "shiwano/nafnet-gguf",
    "nafnet-sidd-width64": hf / "shiwano/nafnet-gguf",
    "nafnet-gopro-width32": hf / "shiwano/nafnet-gguf",
    "nafnet-gopro-width64": hf / "shiwano/nafnet-gguf",
    "real-cugan-x2-conservative": hf / "shiwano/real-cugan-gguf",
    "real-cugan-x4-conservative": hf / "shiwano/real-cugan-gguf",
    "realesrgan-x2plus": sr,
    "realesrgan-x4plus": sr,
    "realesrgan-x4plus-anime-6b": sr,
    "realesr-general-x4v3": sr,
    "realesr-animevideov3": sr,
    "rf-detr-nano": hf / "shiwano/rf-detr-gguf",
    "anyline": hf / "shiwano/anyline-gguf",
}


def measure(command, cuda):
    with tempfile.TemporaryFile(mode="w+") as samples:
        monitor = None
        if cuda:
            monitor = subprocess.Popen(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                    "--loop-ms=20",
                ],
                stdout=samples,
            )
        try:
            peak = 0
            with subprocess.Popen(
                command, stdout=subprocess.PIPE, text=True
            ) as process:
                status = Path(f"/proc/{process.pid}/status")
                while process.poll() is None:
                    try:
                        for line in status.read_text().splitlines():
                            if line.startswith("VmHWM:"):
                                peak = max(peak, int(line.split()[1]))
                    except (FileNotFoundError, ProcessLookupError):
                        break
                    time.sleep(0.02)
                output, _ = process.communicate()
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, command)
        finally:
            if monitor:
                monitor.terminate()
                monitor.wait()
        print(output.strip(), f"peak_rss_kib={peak}", end="")
        if monitor:
            samples.seek(0)
            memory = [int(s) for s in samples if s.strip().isdigit()]
            if monitor.returncode not in (-15, 0) or not memory:
                raise RuntimeError("no nvidia-smi samples")
            print(f" device_peak_mib={max(memory)}", end="")
        print(flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--model", choices=cases, action="append")
    args = parser.parse_args()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    for name in args.model or cases:
        for precision in ("f32", "f16"):
            weights = cases[name] / f"{name}-{precision}.gguf"
            with tempfile.TemporaryDirectory() as directory:
                video = name == "sam2.1-hiera-tiny-video"
                command = [
                    cli,
                    "-m",
                    weights,
                    "-i",
                    root / "tests/upstream/sam2/notebooks/videos/bedroom.mp4"
                    if video or name == "sam3.1-video"
                    else args.image,
                    "-o",
                    directory,
                    "--backend",
                    args.backend,
                    "--threads",
                    str(args.threads),
                    "--benchmark",
                    str(args.runs),
                ]
                if name in (
                    "videoprism-lvt-base",
                    "videomae-base-kinetics",
                    "git-base-vatex",
                ):
                    command[command.index("-i") + 1] = (
                        root
                        / "tests/upstream/videoprism/videoprism/assets/water_bottle_drumming.mp4"
                    )
                if name == "sam3.1-video":
                    command += ["--track", "--text", "person"]
                if video:
                    command += ["--track", "--point", "230,250"]
                if name in (
                    "depth-anything-3-small-video",
                    "video-depth-anything-small",
                    "metric-video-depth-anything-small",
                    "fastdvdnet",
                    "matanyone2",
                    "fgt-lafc",
                    "cotracker3-offline",
                ):
                    clip = Path(directory) / "clip.mkv"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-loop",
                            "1",
                            "-i",
                            args.image,
                            "-s",
                            "161x113",
                            "-frames:v",
                            "5",
                            "-c:v",
                            "ffv1",
                            "-pix_fmt",
                            "bgr0",
                            clip,
                        ],
                        check=True,
                    )
                    command[command.index("-i") + 1] = clip
                    if name == "depth-anything-3-small-video":
                        command += ["--reconstruct", "--input-size", "196"]
                    elif name == "cotracker3-offline":
                        command += ["--point", "80,56", "--point", "15,21"]
                    elif name == "matanyone2":
                        from PIL import Image, ImageDraw

                        mask = Image.new("L", (161, 113))
                        ImageDraw.Draw(mask).ellipse((40, 10, 120, 105), fill=255)
                        mask.save(Path(directory, "initial.png"))
                        command += ["--mask", Path(directory, "initial.png")]
                    elif name == "fgt-lafc":
                        from PIL import Image, ImageDraw

                        mask = Image.new("L", (161, 113))
                        ImageDraw.Draw(mask).rectangle((65, 40, 96, 72), fill=255)
                        for i in range(5):
                            mask.save(Path(directory, f"mask-{i}.png"))
                        raft = cases["raft-small"] / f"raft-small-{precision}.gguf"
                        command += ["--flow-model", raft, "--mask", directory]
                    elif name != "fastdvdnet":
                        command += ["--input-size", "98"]
                if name in ("raft-small", "sea-raft-s", "sea-raft-m", "rife"):
                    command += ["--next", args.image]
                if name in ("sam3", "sam3.1"):
                    command += ["--text", "chair"]
                if name in ("ben2-base", "vitmatte-small-composition-1k"):
                    command += ["--input-size", "512"]
                if name in (
                    "sam-vit-base",
                    "sam2.1-hiera-tiny",
                    "big-lama",
                    "vitmatte-small-composition-1k",
                ):
                    from PIL import Image, ImageDraw

                    with Image.open(args.image) as image:
                        w, h = image.size
                    box = (w // 4, h // 4, w - w // 4, h - h // 4)
                    if name.startswith("sam"):
                        command += ["--box", ",".join(map(str, box))]
                    else:
                        path = Path(directory) / "input-mask.png"
                        mask = Image.new("L", (w, h))
                        ImageDraw.Draw(mask).rectangle(
                            (box[0], box[1], box[2] - 1, box[3] - 1), fill=255
                        )
                        mask.save(path)
                        command += ["--mask", path]
                        if name.startswith("vitmatte"):
                            command += ["--trimap-radius", "10"]
                print(weights.stem, end=" ", flush=True)
                measure(command, args.backend == "cuda")


if __name__ == "__main__":
    main()
