import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from compare_matanyone2 import hf, tests, upstream, video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--track-id", type=int, default=0)
    args = parser.parse_args()
    cli = tests.parent / "build" / args.backend / "imaging-cli"
    dest = tests / "reference/video_matte" / args.backend
    dest.mkdir(parents=True, exist_ok=True)
    shifts = [0, 0, -8, -48, None, 0, 0]
    frames = []
    for i, dx in enumerate(shifts):
        frame = cv2.imread(str(upstream / f"inputs/video/test-sample1/{i:05}.jpg"))
        frame = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        if dx is None:
            frame.fill(128)
        else:
            frame = cv2.warpAffine(
                frame,
                np.float32([[1, 0, dx], [0, 1, 0]]),
                (320, 180),
                borderMode=cv2.BORDER_REPLICATE,
            )
        frames.append(frame)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clip = root / "clip.mkv"
        video(clip, np.stack(frames))

        def run(family, model, source, name, *args_cli):
            out = root / name
            weights = hf / "shiwano" / f"{family}-gguf" / f"{model}.gguf"
            subprocess.run(
                [
                    cli,
                    "--backend",
                    args.backend,
                    "-m",
                    weights,
                    "-i",
                    source,
                    "-o",
                    out,
                    *args_cli,
                ],
                check=True,
            )
            return out

        sam3 = run(
            "sam3", "sam3.1-video-f16", clip, "sam3", "--track", "--text", "person"
        )
        sam2 = run(
            "sam2",
            "sam2.1-hiera-tiny-video-f16",
            clip,
            "sam2",
            "--track",
            "--point",
            "260,103",
            "--point",
            "235,51",
            "--point",
            "214,149",
        )
        masks = [sam3 / f"mask-{i}-{args.track_id}.png" for i in range(len(frames))]
        print("missing", [i for i, mask in enumerate(masks) if not mask.exists()])
        predictions = {}
        for name, mask in [("sam2", sam2 / "mask-0.png"), ("sam3", masks[0])]:
            out = run(
                "matanyone2", "matanyone2-f32", clip, name + "-matte", "--mask", mask
            )
            predictions[name] = [
                np.load(out / f"alpha_{i}.npy")[:, :, 0] for i in range(len(frames))
            ]
        vit, smooth, biref = [], [], []
        y, x = np.indices((180, 320), dtype=np.float32)
        for i, frame in enumerate(frames):
            path = root / f"{i}.png"
            cv2.imwrite(str(path), frame)
            out = run("birefnet", "birefnet-matting-f16", path, f"bi{i}")
            biref.append(cv2.imread(str(out / "mask.png"), 0) / 255.0)
            if not masks[i].exists():
                vit.append(np.zeros_like(x))
                smooth.append(vit[-1])
                continue
            out = run(
                "vitmatte",
                "vitmatte-small-composition-1k-f16",
                path,
                f"vit{i}",
                "--mask",
                masks[i],
                "--trimap-radius",
                "6",
                "--input-size",
                "512",
            )
            vit.append(cv2.imread(str(out / "mask.png"), 0).astype(np.float32) / 255)
            if not i or not masks[i - 1].exists():
                smooth.append(vit[-1])
                continue
            flow = run(
                "raft",
                "raft-small-f32",
                path,
                f"flow{i}",
                "--next",
                root / f"{i - 1}.png",
            )
            prev = cv2.remap(
                smooth[-1],
                x + np.load(flow / "flow_x.npy")[:, :, 0],
                y + np.load(flow / "flow_y.npy")[:, :, 0],
                cv2.INTER_LINEAR,
            )
            smooth.append(0.75 * vit[-1] + 0.25 * prev)
        predictions.update(vit=vit, raft=smooth, biref=biref)
        for name, alphas in predictions.items():
            scores = []
            for i in (1, 2, 3, 6):
                dx = shifts[i] - shifts[i - 1]
                prev = cv2.remap(alphas[i - 1], x - dx, y, cv2.INTER_NEAREST)
                band = cv2.morphologyEx(
                    (prev > 0.5).astype(np.uint8),
                    cv2.MORPH_GRADIENT,
                    np.ones((5, 5), np.uint8),
                )
                valid = (band > 0) & (x - dx < 320)
                if valid.any():
                    scores.append(abs(prev - alphas[i])[valid].mean())
            error = np.abs(np.array(alphas) - biref)
            print(
                name,
                "MAE vs BiRefNet",
                error.mean(),
                "visible",
                error[[dx is not None for dx in shifts]].mean(),
                "edge",
                np.mean(scores),
                "hidden",
                alphas[4].mean(),
                "return",
                alphas[5].mean(),
                flush=True,
            )
            np.save(dest / f"{name}.npy", np.stack(alphas))
            for bg in (0, 255):
                panels = [
                    frames[i] * alphas[i][:, :, None] + bg * (1 - alphas[i][:, :, None])
                    for i in (0, 3, 4, 5)
                ]
                cv2.imwrite(
                    str(dest / f"{name}-{bg}.png"),
                    np.hstack(panels).round().astype(np.uint8),
                )


if __name__ == "__main__":
    main()
