import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models.optical_flow import raft_small

root = Path(__file__).resolve().parents[1]
hf = root.parent / "ggen/models/huggingface.co"


@torch.inference_mode()
def predict(model, a, b):
    h, w = a.shape[:2]
    x = torch.from_numpy(np.stack([a, b])).permute(0, 3, 1, 2) / 255 * 2 - 1
    padding = (0, max(128 - w, -w % 8), 0, max(128 - h, -h % 8))
    x = torch.nn.functional.pad(x, padding, mode="replicate")
    flow = model(x[:1], x[1:], num_flow_updates=12)[-1]
    return flow[0, :, :h, :w].permute(1, 2, 0).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    precision = "f16" if args.f16 else "f32"
    weights = hf / f"shiwano/raft-gguf/raft-small-{precision}.gguf"
    checkpoint = hf / "hr16/RAFT-v2/raft_small_C_T_V2-01064c6d.pth"
    torch.set_num_threads(8)
    model = raft_small(weights=None).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    office = root / "tests/upstream/moge/example_images/02_Office.jpg"
    image = np.asarray(Image.open(office).convert("RGB").resize((257, 145)))
    video = root / "tests/upstream/sam2/demo/data/gallery/01_dog.mp4"
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", video, "-frames:v", "4", "-s", "256x144",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    frames = np.frombuffer(raw, np.uint8).reshape(4, 144, 256, 3)
    cases = [
        ("same", image, image, (0, 0)),
        ("shift", image, np.roll(image, (5, -8), (0, 1)), (-8, 5)),
        *((f"dog-{i}", frames[i], frames[i + 1], None) for i in range(3)),
    ]
    reference = root / "tests/reference" / f"{weights.stem}-{args.backend}"
    reference.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        for name, a, b, expected in cases:
            ref = predict(model, a, b)
            Image.fromarray(a).save(path / "a.png")
            Image.fromarray(b).save(path / "b.png")
            subprocess.run([
                cli, "-m", weights, "--backend", args.backend, "--threads", "8",
                "-i", path / "a.png", "--next", path / "b.png", "-o", path / name,
            ], check=True)
            flow = np.concatenate([np.load(path / name / f"flow_{axis}.npy") for axis in "xy"], axis=2)
            np.savez(reference / f"{name}.npz", reference=ref, actual=flow)
            assert flow.shape == ref.shape and flow.dtype == np.float32
            epe = np.linalg.norm(flow - ref, axis=2).mean()
            median = np.median(flow[24:-24, 24:-24], axis=(0, 1))
            print(f"{name} mean EPE={epe:.6f} px median={median}", flush=True)
            assert epe < (0.1 if args.f16 else 0.01)
            if expected is not None:
                np.testing.assert_allclose(median, expected, atol=0.5)


if __name__ == "__main__":
    main()
