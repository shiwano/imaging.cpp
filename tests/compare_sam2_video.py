import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

root = Path(__file__).resolve().parents[1]
upstream = root / "tests/upstream/sam2"
sys.path.insert(0, str(upstream))
hf = root.parent / "ggen/models/huggingface.co"
video = upstream / "notebooks/videos/bedroom.mp4"
prompts = {0: ([230, 250], [1]), 120: ([0, 164, 174, 412], [2, 3])}


@torch.inference_mode()
def reference(device, count):
    from sam2.build_sam import build_sam2

    torch.set_num_threads(8)
    model = build_sam2(
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        hf / "facebook/sam2.1-hiera-tiny/sam2.1_hiera_tiny.pt",
        device=device,
        apply_postprocessing=False,
    )
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        video,
        "-frames:v",
        str(count),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    history = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        assert decoder.stdout is not None
        for i in range(count):
            rgb = np.frombuffer(decoder.stdout.read(960 * 540 * 3), np.uint8).reshape(
                540, 960, 3
            )
            x = torch.tensor(rgb, device=device).permute(2, 0, 1)[None].float() / 255
            x = F.interpolate(
                x, (1024, 1024), mode="bilinear", align_corners=False, antialias=True
            )
            x = (x - x.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / x.new_tensor(
                [0.229, 0.224, 0.225]
            )[:, None, None]
            points = None
            if i in prompts:
                for outputs in history.values():
                    outputs.clear()
                coords, labels = prompts[i]
                points = {
                    "point_coords": x.new_tensor(coords).reshape(1, -1, 2)
                    / x.new_tensor([960, 540])
                    * 1024,
                    "point_labels": torch.tensor([labels], device=device),
                }
            features = model._prepare_backbone_features(model.forward_image(x))[1:]
            out = model.track_step(
                i, points is not None, *features, points, None, history, 200
            )
            history["cond_frame_outputs" if points else "non_cond_frame_outputs"][i] = (
                out
            )
            history["non_cond_frame_outputs"].pop(i - 16, None)
            yield (
                F.interpolate(
                    out["pred_masks"], (540, 960), mode="bilinear", align_corners=False
                )[0, 0]
                .cpu()
                .numpy()
                > 0
            )
        if decoder.wait():
            raise RuntimeError("ffmpeg failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument(
        "--frames", type=int, default=200, choices=range(1, 201), metavar="1..200"
    )
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    weights = hf / f"shiwano/sam2-gguf/sam2.1-hiera-tiny-video-{precision}.gguf"

    output = root / "tests/reference"
    output.mkdir(exist_ok=True)
    directory = tempfile.mkdtemp(
        dir=output, prefix=f"sam2-video-{args.backend}-{precision}-"
    )
    command = [
        cli,
        "-m",
        weights,
        "-i",
        video,
        "-o",
        directory,
        "--backend",
        args.backend,
        "--track",
        "--point",
        "230,250",
        "--benchmark",
        str(args.frames),
    ]
    invalid = subprocess.run(
        [*command, "--box", "0,0,0,20"], check=False, capture_output=True, text=True
    )
    assert invalid.returncode and "invalid SAM box" in invalid.stderr
    masks = Path(directory)
    short = [*command[:-1], "1"]
    outside = subprocess.run(
        [*short, "--rebox", "1,0,164,174,412"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert outside.returncode == 2 and "--rebox outside video" in outside.stderr
    assert not list(masks.iterdir())
    existing = masks / "mask-1.png"
    existing.write_bytes(b"keep")
    collision = subprocess.run(
        [*command[:-1], "2"], check=False, capture_output=True, text=True
    )
    assert collision.returncode and "output exists" in collision.stderr
    assert list(masks.iterdir()) == [existing] and existing.read_bytes() == b"keep"
    existing.unlink()
    if args.frames > 120:
        command += ["--rebox", "120,0,164,174,412"]
    subprocess.run(command, check=True)
    assert len(list(masks.glob("mask-*.png"))) == args.frames
    scores = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for i, expected in enumerate(reference(device, args.frames)):
        actual = np.asarray(Image.open(masks / f"mask-{i}.png"))
        assert actual.shape == expected.shape and np.isin(actual, [0, 255]).all()
        union = np.count_nonzero(expected | (actual > 0))
        scores.append(np.count_nonzero(expected & (actual > 0)) / union if union else 1)
    np.savetxt(masks / "iou.txt", scores)
    for start, end in [(0, 40), (40, 100), (100, 120), (120, 200)]:
        part = scores[start:end]
        if part:
            print(
                f"{start}..{start + len(part) - 1} mean IoU={np.mean(part):.5f} min={min(part):.5f}"
            )
    print(masks, "mean IoU", np.mean(scores))
    assert np.mean(scores) > 0.95


if __name__ == "__main__":
    main()
