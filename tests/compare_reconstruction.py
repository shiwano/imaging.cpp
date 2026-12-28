import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from benchmark import hf, measure
from compare_depth_anything3 import load, pose_encoding_to_extri_intri

width, height = 196, 140
offsets = np.array([[0, 0], [6, 1], [12, 3], [18, 6], [24, 8], [30, 9], [36, 9]])
pixels = np.indices((height, width))[::-1].transpose(1, 2, 0) + 0.5


@torch.inference_mode()
def reference(models, rgb, window):
    backbone, head, camera = models
    x = torch.tensor(rgb).float() / 255
    x = (x - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    depths, poses, intrinsics = [], [], []
    for start in range(0, len(rgb) - 1, window - 1):
        views = x[start : start + window].permute(0, 3, 1, 2)[None]
        feats, _ = backbone(views, ref_view_strategy="first")
        z = head(feats, height, width, patch_start_idx=0).depth[0].numpy()
        c, k = pose_encoding_to_extri_intri(camera(feats[-1][1]), (height, width))
        c2w = np.tile(np.eye(4), (len(z), 1, 1))
        c2w[:, :3] = c[0].numpy()
        scale = 1
        anchor = np.eye(4)
        if start:
            ratio = (depths[-1] / z[0]).ravel()
            scale = np.partition(ratio, ratio.size // 2)[ratio.size // 2]
            anchor = poses[-1]
        c2w[:, :3, 3] *= scale
        aligned = np.linalg.inv(c2w) @ c2w[0] @ anchor
        skip = int(start > 0)
        depths.extend(z[skip:] * scale)
        poses.extend(aligned[skip:])
        intrinsics.extend(k[0, skip:].numpy())
    return np.stack(depths), np.stack(poses)[:, :3], np.stack(intrinsics)


def metrics(z, poses, k, points):
    r, t = poses[:, :, :3], poses[:, :, 3]
    centers = -(r.transpose(0, 2, 1) @ t[..., None])[..., 0]
    truth = np.column_stack((offsets / width, np.zeros(len(offsets))))
    a, b = centers - centers.mean(0), truth - truth.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    scale = ((a @ rotation) * b).sum() / (a * a).sum()
    error = scale * a @ rotation - b
    ate = np.linalg.norm(error, axis=1)
    steps = (r[:-1] @ np.diff(centers, axis=0)[..., None])[..., 0]
    rpe = np.linalg.norm(scale * steps - np.diff(truth, axis=0), axis=1)
    relative = r[:-1] @ r[1:].transpose(0, 2, 1)
    angles = np.arccos(np.clip((relative.trace(axis1=1, axis2=2) - 1) / 2, -1, 1))
    reprojection = []
    np.testing.assert_array_equal(poses[0], np.eye(4)[:3])
    for i, cloud in enumerate(points):
        local = cloud @ r[i].T + t[i]
        np.testing.assert_allclose(local[..., 2], z[i], rtol=1e-5, atol=1e-5)
        uv = local @ k[i].T
        np.testing.assert_allclose(uv[..., :2] / uv[..., 2:], pixels, atol=0.002)
        if i:
            uv = (points[i - 1] @ r[i].T + t[i]) @ k[i].T
            target = pixels + offsets[i - 1] - offsets[i]
            valid = (target >= 0).all(-1)
            residual = uv[..., :2] / uv[..., 2:] - target
            reprojection.append(np.linalg.norm(residual[valid], axis=1))
    print(
        f"reprojection_px={np.mean(np.concatenate(reprojection)):.5f} ATE={np.mean(ate**2) ** 0.5:.6f} "
        f"RPE={np.mean(rpe**2) ** 0.5:.6f} RPE_deg={np.degrees(np.mean(angles**2) ** 0.5):.4f} "
        f"drift={np.linalg.norm(error[-1] - error[0]):.6f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    precision = "f16" if args.f16 else "f32"
    model = (
        hf
        / "shiwano/depth-anything-gguf"
        / f"depth-anything-3-small-video-{precision}.gguf"
    )
    torch.set_num_threads(6)
    models = load(hf / "depth-anything/DA3-SMALL")
    texture = cv2.resize(cv2.imread(str(args.image)), (width + 36, height + 9))
    rgb = np.stack([texture[y : y + height, x : x + width, ::-1] for x, y in offsets])
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "plane.mkv"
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
                f"{width}x{height}",
                "-i",
                "-",
                "-c:v",
                "ffv1",
                "-pix_fmt",
                "bgr0",
                clip,
            ],
            input=rgb.tobytes(),
            check=True,
        )
        for window in (2, 3, 4):
            print(args.backend, precision, window, flush=True)
            out = Path(tmp) / str(window)
            command = [
                args.cli,
                "-m",
                model,
                "-i",
                clip,
                "-o",
                out,
                "--backend",
                args.backend,
                "--reconstruct",
                "--window",
                str(window),
                "--input-size",
                str(width),
                "--threads",
                "10",
            ]
            if args.benchmark:
                measure([*command, "--benchmark", "3"], args.backend == "cuda")
            else:
                subprocess.run(command, check=True)

            def read(name):
                return np.stack(
                    [np.load(out / f"{name}_{i}.npy") for i in range(len(rgb))]
                )

            z, poses, k = read("depth")[..., 0], read("extrinsics"), read("intrinsics")
            expected, extrinsics, intrinsics = reference(models, rgb, window)
            errors = (
                np.mean(abs(z / expected - 1)),
                np.max(abs(poses - extrinsics)),
                np.max(abs(k - intrinsics)) / width,
            )
            print("depth_rel pose_max K_max/width", *map(float, errors))
            metrics(z, poses, k, read("points"))
            assert all(error < 0.01 for error in errors)


if __name__ == "__main__":
    main()
