import argparse
import json
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from references import sha256, upstream

sys.path[:0] = [str(upstream / name) for name in ("moge", "da", "utils3d", "flex")]

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co"
backends = ("cpu", "cuda", "vulkan", "rocm", "metal")


def check(name, value, limit):
    print(f"{name}: {value:.7g} (limit {limit})")
    if not np.isfinite(value) or value > limit:
        raise AssertionError(f"{name}: {value} > {limit}")


def relative_l2(actual, expected):
    np.testing.assert_equal(actual.shape, expected.shape)
    return np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-8)


def moge_reference(image, checkpoint, tokens, stages, refine_steps):
    if refine_steps is None:
        from moge.model.v2 import MoGeModel
    else:
        from moge.model.v3 import MoGeModel

    def save_stage(name, tensor):
        value = tensor[0].permute(1, 2, 0) if tensor.ndim == 4 else tensor
        stages[name] = value.detach().cpu().numpy().copy()

    model = MoGeModel.from_pretrained(checkpoint).eval()
    if refine_steps is not None and refine_steps > 0:
        model.cuda()
    model.encoder.backbone.patch_embed.register_forward_pre_hook(
        lambda module, inputs: save_stage("preprocess", inputs[0])
    )
    model.encoder.register_forward_hook(
        lambda module, inputs, output: save_stage("encoder", output[0])
    )
    model.scale_head.register_forward_hook(
        lambda module, inputs, output: save_stage("scale_head", output)
    )
    for name in ("points_head", "mask_head", "normal_head"):
        getattr(model, name).register_forward_hook(
            lambda module, inputs, output, name=name: save_stage(name, output[-1])
        )
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    kwargs = {} if refine_steps is None else {"refine_steps": refine_steps}
    prediction = model.infer(pixels, num_tokens=tokens, use_fp16=False, **kwargs)
    reference = {name: value.cpu().numpy() for name, value in prediction.items()}
    reference["intrinsics"][:2] *= np.array(image.size)[:, None]
    return reference


def compare_maps(path, reference, cpu):
    mask = np.asarray(Image.open(path / "mask.png"))
    np.testing.assert_equal(mask.shape, reference["mask"].shape)
    check(
        "mask disagreement",
        np.mean(mask != reference["mask"] * 255),
        1e-4 if cpu else 0.002,
    )
    valid = (mask == 255) & reference["mask"]
    if not valid.any():
        raise ValueError("no shared valid pixels")
    for name in ("depth", "normal", "points"):
        data = np.load(path / f"{name}.npy")
        np.testing.assert_equal(data.shape, (*mask.shape, 1 if name == "depth" else 3))
        if data.dtype != np.dtype("<f4"):
            raise AssertionError(data.dtype)
        actual = data[valid]
        expected = reference[name][valid].reshape(actual.shape)
        diff = np.abs(actual - expected)
        print(name, "MAE", diff.mean(), "max", diff.max())
        if name == "depth":
            check(
                "depth mean relative error",
                (diff / expected).mean(),
                0.0005 if cpu else 0.005,
            )
        elif name == "normal":
            dots = (actual * expected).sum(axis=1)
            check(
                "normal mean degrees",
                np.rad2deg(np.arccos(dots.clip(-1, 1))).mean(),
                0.05 if cpu else 0.3,
            )
        else:
            check(
                "points relative L2",
                relative_l2(actual, expected),
                0.001 if cpu else 0.01,
            )
    matrix = np.array(json.loads((path / "intrinsics.json").read_text()))
    np.testing.assert_equal(matrix.shape, (3, 3))
    check(
        "intrinsics max pixel error",
        np.abs(matrix - reference["intrinsics"]).max(),
        0.5 if cpu else 3.0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--cli", type=Path, default=root / "build/cpu/imaging-cli")
    parser.add_argument("--backend", choices=backends, default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=1200)
    parser.add_argument("--trace", action="store_true")
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--depth-anything2", action="store_true")
    family.add_argument("--moge-3", action="store_true")
    parser.add_argument("--refine-steps", type=int)
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    if args.moge_3:
        if args.refine_steps is not None and args.refine_steps < 0:
            parser.error("--refine-steps must be nonnegative")
        if args.refine_steps is None:
            args.refine_steps = 3
        if args.trace and args.refine_steps:
            parser.error("--trace requires --refine-steps 0 for MoGe-3")
    elif args.refine_steps is not None:
        parser.error("--refine-steps requires --moge-3")
    precision = "f16" if args.f16 else "f32"
    if args.depth_anything2:
        directory = models / "depth-anything/Depth-Anything-V2-Small"
        checkpoint = directory / "depth_anything_v2_vits.pth"
        gguf = directory / f"depth-anything-v2-vits-{precision}.gguf"
        parameters = ["--input-size", str(args.input_size)]
        if args.trace:
            parser.error("--trace requires MoGe")
    else:
        arch = "moge-3-vitl" if args.moge_3 else "moge-2-vitl-normal"
        directory = models / "microsoft" / arch
        checkpoint = directory / "model.pt"
        gguf = directory / f"{arch}-{precision}.gguf"
        parameters = ["--tokens", str(args.tokens)]
        if args.moge_3:
            parameters.extend(["--refine-steps", str(args.refine_steps)])
    for file in (checkpoint, gguf, args.cli):
        if not file.is_file():
            parser.error(f"missing file: {file}")
    image = Image.open(args.image).convert("RGB")
    torch.set_num_threads(6)
    stages = {}
    if args.depth_anything2:
        from depth_anything_v2.dpt import DepthAnythingV2

        model = DepthAnythingV2(
            encoder="vits", features=64, out_channels=[48, 96, 192, 384]
        ).eval()
        model.load_state_dict(
            torch.load(checkpoint, weights_only=True, map_location="cpu")
        )
        depth = model.infer_image(np.array(image)[:, :, ::-1].copy(), args.input_size)
        reference = {"depth": depth[:, :, None]}
    else:
        reference = moge_reference(
            image, checkpoint, args.tokens, stages, args.refine_steps
        )

    meta = dict(
        image=sha256(args.image),
        checkpoint=sha256(checkpoint),
        gguf=sha256(gguf),
        parameters=parameters,
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        torchvision=version("torchvision"),
        pillow=version("pillow"),
        scipy=version("scipy"),
        reference_threads=torch.get_num_threads(),
    )
    directory = root / "tests/reference"
    directory.mkdir(exist_ok=True)
    settings = "-".join(parameters[1::2])
    target = directory / f"{gguf.stem}-{meta['image']}-{settings}.npz"
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
        np.savez(temp, **reference, **stages, metadata=json.dumps(meta))
    Path(temp.name).replace(target)

    cpu = args.backend == "cpu" and not args.f16
    with tempfile.TemporaryDirectory() as output:
        path = Path(output)
        image.save(path / "image.png")
        subprocess.run(
            [
                args.cli,
                "-m",
                gguf,
                "-i",
                path / "image.png",
                "-o",
                path,
                *parameters,
                "--threads",
                "10",
                "--backend",
                args.backend,
                "--device",
                str(args.device),
            ],
            check=True,
        )
        if args.depth_anything2:
            check(
                "relative depth L2",
                relative_l2(np.load(path / "depth.npy"), reference["depth"]),
                0.0002 if cpu else 0.005,
            )
            return
        compare_maps(path, reference, cpu)
        if args.trace:
            executable = args.cli.resolve().with_name("test-trace" + args.cli.suffix)
            (path / "input.rgb").write_bytes(image.tobytes())
            subprocess.run(
                [
                    executable,
                    gguf,
                    args.backend,
                    str(image.width),
                    str(image.height),
                    str(args.tokens),
                    "input.rgb",
                    str(args.device),
                ],
                cwd=path,
                check=True,
            )
            for name in ("depth", "points", "normal"):
                saved = np.load(path / f"{name}.npy")
                raw = np.fromfile(path / f"{name}.bin", dtype="<f4")
                np.testing.assert_array_equal(saved.ravel(), raw)
            mask = np.asarray(Image.open(path / "mask.png"))
            np.testing.assert_array_equal(
                mask.ravel(), np.fromfile(path / "mask.bin", dtype="u1")
            )
            matrix = np.array(
                json.loads((path / "intrinsics.json").read_text()), dtype="<f4"
            )
            np.testing.assert_array_equal(
                matrix.ravel(), np.fromfile(path / "intrinsics.bin", dtype="<f4")
            )
            for name, expected in stages.items():
                actual = np.fromfile(path / f"{name}.f32", dtype="<f4")
                if name == "scale_head":
                    check(
                        "scale_head absolute error",
                        abs(actual.item() - expected.item()),
                        0.0001 if cpu else 0.005,
                    )
                    continue
                if name == "preprocess":
                    expected = expected.transpose(2, 0, 1)
                check(
                    name + " relative L2",
                    relative_l2(actual, expected.flatten()),
                    0.001 if cpu else 0.02,
                )


if __name__ == "__main__":
    main()
