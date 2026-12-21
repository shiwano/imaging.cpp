import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.convert.moge import load_checkpoint, write_gguf


def reference(image, tokens, small=False):
    state = {}
    base = "pretrained." if small else "encoder.backbone."
    dim, interval = (384, 3) if small else (1024, 6)

    def param(name, *shape, constant=None):
        value = (
            torch.full(shape, constant)
            if constant is not None
            else torch.randn(shape) * (0.5 / math.sqrt(math.prod(shape[1:])))
        )
        state[name] = value
        return value

    def linear(x, name, out):
        return F.linear(
            x,
            param(name + ".weight", out, x.shape[-1]),
            param(name + ".bias", out, constant=0.01),
        )

    def norm(x, name):
        if name + ".weight" not in state:
            param(name + ".weight", dim, constant=1.0)
            param(name + ".bias", dim, constant=0.0)
        return F.layer_norm(
            x, (dim,), state[name + ".weight"], state[name + ".bias"], 1e-6
        )

    def conv(x, name, out, k=1):
        weight = param(name + ".weight", out, x.shape[1], k, k)
        bias = param(name + ".bias", out, constant=0.01)
        if name == "points_head.output_blocks.4":
            weight[:2].zero_()
            bias[:2].zero_()
        if name == "mask_head.output_blocks.4":
            bias.fill_(1.0)
        if k == 3:
            x = F.pad(x, (1, 1, 1, 1), mode="replicate")
        return F.conv2d(x, weight, bias)

    height, width = image.shape[:2]
    aspect = width / height
    h, w = round((tokens / aspect) ** 0.5), round((tokens * aspect) ** 0.5)
    x = torch.from_numpy(image).float().permute(2, 0, 1)[None] / 255
    if small:
        h, w = tokens // 14, round(tokens / 14 * aspect)
        x = F.interpolate(x, (h * 14, w * 14), mode="bicubic")
        x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor(
            [0.229, 0.224, 0.225]
        )[:, None, None]
    else:
        x = F.interpolate(x, (h * 14, w * 14), mode="bilinear", antialias=True)
        x = (x - param("encoder.image_mean", 1, 3, 1, 1, constant=0.45)) / param(
            "encoder.image_std", 1, 3, 1, 1, constant=0.22
        )
    x = F.conv2d(
        x,
        param(base + "patch_embed.proj.weight", dim, 3, 14, 14),
        param(base + "patch_embed.proj.bias", dim, constant=0.0),
        stride=14,
    )
    x = torch.cat(
        [param(base + "cls_token", 1, 1, dim), x.flatten(2).transpose(1, 2)], dim=1
    )
    pos = param(base + "pos_embed", 1, 1370, dim)
    spatial = pos[:, 1:].transpose(1, 2).reshape(1, dim, 37, 37)
    spatial = F.interpolate(
        spatial, scale_factor=((h + 0.1) / 37, (w + 0.1) / 37), mode="bicubic"
    )
    x += torch.cat([pos[:, :1], spatial.flatten(2).transpose(1, 2)], dim=1)
    features = []
    for i in range(4 * interval):
        block = base + f"blocks.{i}."
        qkv = linear(norm(x, block + "norm1"), block + "attn.qkv", 3 * dim)
        q, k, v = qkv.reshape(1, -1, 3, dim // 64, 64).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        x = x + linear(y, block + "attn.proj", dim) * param(
            block + "ls1.gamma", dim, constant=0.5
        )
        y = F.gelu(linear(norm(x, block + "norm2"), block + "mlp.fc1", 4 * dim))
        x = x + linear(y, block + "mlp.fc2", dim) * param(
            block + "ls2.gamma", dim, constant=0.5
        )
        if (i + 1) % interval == 0:
            features.append(norm(x, base + "norm"))
    cls = features[-1][:, 0]
    features = [
        level[:, 1:].transpose(1, 2).reshape(1, dim, h, w) for level in features
    ]
    if small:
        return state, {"depth": dpt(features, param, height, width)}
    projected = [
        conv(level, f"encoder.output_projections.{i}", dim)
        for i, level in enumerate(features)
    ]
    features = torch.stack(projected).sum(dim=0)
    scale = F.relu(linear(cls, "scale_head.0", 1024))
    scale = F.relu(linear(scale, "scale_head.2", 1024))
    scale = linear(scale, "scale_head.4", 1).exp()

    def stack(name, inputs):
        dims = [1024, 256, 128, 64, 32]
        outputs = []
        x = 0
        for i, dim in enumerate(dims):
            x = x + conv(inputs[i], f"{name}.input_blocks.{i}", dim)
            if 0 < i < 4:
                for j in range(2 if name == "neck" else 1):
                    key = f"{name}.res_blocks.{i}.{j}.layers."
                    y = conv(F.relu(x), key + "2", dim, 3)
                    x = x + conv(F.relu(y), key + "5", dim, 3)
            outputs.append(x)
            key = f"{name}.resamplers.{i}."
            if i < 3:
                x = F.conv_transpose2d(
                    x,
                    param(key + "0.weight", dim, dims[i + 1], 2, 2),
                    param(key + "0.bias", dims[i + 1], constant=0.01),
                    stride=2,
                )
            elif i == 3:
                x = F.interpolate(x, scale_factor=2, mode="bilinear")
            if i < 4:
                x = conv(x, key + "1", dims[i + 1], 3)
        return outputs

    uv = []
    for i in range(5):
        rows, cols = h << i, w << i
        v, u = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
        uv.append(
            torch.stack(
                [((2 * u + 1) / cols - 1) * width, ((2 * v + 1) / rows - 1) * height]
            )[None]
            / math.hypot(width, height)
        )
    uv[0] = torch.cat([features, uv[0]], dim=1)
    neck = stack("neck", uv)

    def head(name, out):
        y = conv(stack(name, neck)[-1], name + ".output_blocks.4", out)
        return F.interpolate(y, (height, width), mode="bilinear")[0].permute(1, 2, 0)

    depth = head("points_head", 3)[:, :, 2:].exp() * scale
    normal = F.normalize(head("normal_head", 3), dim=-1)
    mask = head("mask_head", 1)[:, :, 0] > 0
    return state, {
        "depth": depth.numpy(),
        "normal": normal.numpy(),
        "mask": mask.numpy(),
    }


def dpt(features, param, height, width):
    def conv(x, name, channels, kernel=1, stride=1, bias=True):
        weight = param(name + ".weight", channels, x.shape[1], kernel, kernel)
        b = param(name + ".bias", channels, constant=0.1) if bias else None
        return F.conv2d(x, weight, b, stride=stride, padding=kernel // 2)

    def residual(x, name):
        y = conv(F.relu(x), name + ".conv1", 64, 3)
        return x + conv(F.relu(y), name + ".conv2", 64, 3)

    def resize(x, size):
        return F.interpolate(x, size=size, mode="bilinear", align_corners=True)

    levels = []
    base = "depth_head.scratch."
    for i, level in enumerate(features):
        channels = 48 << i
        x = conv(level, f"depth_head.projects.{i}", channels)
        key = f"depth_head.resize_layers.{i}"
        if i < 2:
            k = 4 >> i
            x = F.conv_transpose2d(
                x,
                param(key + ".weight", channels, channels, k, k),
                param(key + ".bias", channels, constant=0.1),
                stride=k,
            )
        elif i == 3:
            x = conv(x, key, channels, 3, 2)
        levels.append(conv(x, base + f"layer{i + 1}_rn", 64, 3, bias=False))
    x = levels[-1]
    for i in reversed(range(4)):
        name = base + f"refinenet{i + 1}"
        if i < 3:
            x = x + residual(levels[i], name + ".resConfUnit1")
        x = residual(x, name + ".resConfUnit2")
        size = levels[i - 1].shape[-2:] if i else tuple(2 * n for n in x.shape[-2:])
        x = conv(resize(x, size), name + ".out_conv", 64)
    x = resize(
        conv(x, base + "output_conv1", 32, 3),
        tuple(14 * n for n in features[0].shape[-2:]),
    )
    x = F.relu(conv(x, base + "output_conv2.0", 32, 3))
    x = F.relu(conv(x, base + "output_conv2.2", 1))
    return resize(x, (height, width))[0].permute(1, 2, 0).numpy()


def test_depth_anything2(cli, backend, image, session_test):
    state, expected = reference(image, 42, small=True)
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)
        checkpoint = path / "fixture.pth"
        model = path / "fixture.gguf"
        torch.save(state, checkpoint)
        converter = (
            Path(__file__).resolve().parents[1] / "scripts/convert/depth_anything2.py"
        )
        subprocess.run([sys.executable, converter, checkpoint, model], check=True)
        if session_test:
            subprocess.run([session_test, model], check=True)
        Image.fromarray(image).save(path / "in.png")
        output = path / "result"
        args = [
            cli,
            "-m",
            model,
            "-i",
            path / "in.png",
            "-o",
            output,
            "--backend",
            backend,
            "--input-size",
            "42",
        ]
        subprocess.run(args, check=True)
        assert {p.name for p in output.iterdir()} == {"depth.npy", "depth.png"}
        np.testing.assert_allclose(
            np.load(output / "depth.npy"),
            expected["depth"],
            atol=0.001 if backend == "cuda" else 1e-5,
        )
        assert (
            subprocess.run(args + ["--tokens", "10"], capture_output=True).returncode
            == 2
        )


def add_refiner(config, state):
    channels = [32, 64, 128, 256, 512]
    config.pop("remap_output")
    config["refiner_depth_resolution"] = 256
    config["refiner"] = {
        "model_channels": channels,
        "downsample_factors": [2] * 4,
        "encoder_blocks_per_level": 1,
        "decoder_blocks_per_level": 1,
        "bottleneck_blocks": 1,
    }

    def layer(name, *shape):
        weight = torch.zeros(*shape)
        bias = torch.zeros(shape[0])
        state[f"refiner.{name}.weight"] = weight
        state[f"refiner.{name}.bias"] = bias
        return weight, bias

    def block(name, dim):
        layer(name + ".0.norm1", dim)
        for number in (1, 2):
            layer(f"{name}.0.conv{number}", dim, 3, 3, 3, dim)

    # Propagate a constant through pooling, the bottleneck and all four skips.
    layer("input_proj", 32, 3)[1][0] = 1
    for i, dim in enumerate(channels):
        block(f"down_stages.{i}", dim)
        if i == 4:
            break
        layer(f"downsample_blocks.{i}.linear", 2 * dim, dim)[0][0, 0] = 1
        layer(f"upsample_blocks.{3 - i}.linear", dim, 2 * dim)[0][0, 0] = 1
        block(f"up_stages.{3 - i}", dim)
    layer("encoder_fuse", 512, 1026)
    layer("fuse_proj.0", 512, 1024)[0][0, 0] = 1
    layer("fuse_proj.2", 512, 512)[0][0, 0] = 1
    block("bottleneck_stage", 512)
    state["refiner.bottleneck_stage.0.conv1.bias"][0] = 1
    state["refiner.bottleneck_stage.0.conv2.weight"][0, 1, 1, 1, 0] = 1
    layer("out_proj", 1, 32)[0][0, 0] = 0.02
    return 0.02 * (4 + 2 * F.silu(torch.tensor(1.0)).item())


def main(cli, backend="cpu", tokens="6", session_test=None):
    torch.set_num_threads(4)
    torch.manual_seed(123)
    image = np.random.default_rng(123).integers(
        0, 256, size=(37, 53, 3), dtype=np.uint8
    )
    if tokens == "depth-anything2":
        test_depth_anything2(cli, backend, image, session_test)
        return
    v3 = tokens == "moge-3"
    if v3:
        tokens = "6"
    state, expected = reference(image, int(tokens))
    depth, normal, mask = expected["depth"], expected["normal"], expected["mask"]
    with (
        tempfile.TemporaryDirectory() as root,
        os.fdopen(os.memfd_create("fixture"), "wb") as file,
    ):
        config = {
            "encoder": {
                "backbone": "dinov2_vitl14",
                "intermediate_layers": [5, 11, 17, 23],
            },
            "normal_head": {"dim_out": [None, None, None, None, 3]},
            "remap_output": "exp",
        }
        delta = add_refiner(config, state) if v3 else 0
        with os.fdopen(os.memfd_create("checkpoint"), "wb") as checkpoint:
            torch.save({"model_config": config, "model": state}, checkpoint)
            checkpoint.flush()
            del state
            write_gguf(file, load_checkpoint(f"/proc/self/fd/{checkpoint.fileno()}"))
        file.flush()
        if session_test:
            subprocess.run(
                [session_test, f"/proc/self/fd/{file.fileno()}"],
                pass_fds=[file.fileno()],
                check=True,
            )
        path = Path(root)
        Image.fromarray(image).save(path / "in.png")
        args = [
            cli,
            "-m",
            f"/proc/self/fd/{file.fileno()}",
            "-i",
            str(path / "in.png"),
            "-o",
            str(path),
            "--backend",
            backend,
            "--tokens",
            tokens,
            "--threads",
            "8",
        ]
        if tokens == "6":
            args.extend(["--benchmark", "1"])
        subprocess.run(args, pass_fds=[file.fileno()], check=True)
        if v3:
            initial = path / "initial"
            subprocess.run(
                [*args[:6], str(initial), *args[7:], "--refine-steps", "0"],
                pass_fds=[file.fileno()],
                check=True,
            )
            np.testing.assert_allclose(np.load(initial / "depth.npy"), depth, atol=1e-5)
            depth = depth * math.exp(3 * delta)
        for name, target in (("depth", depth), ("normal", normal)):
            diff = np.abs(np.load(path / (name + ".npy")) - target)
            print(name, "max", diff.max(), "mean", diff.mean())
        # ggml can use TF32 for F32 matrix products on Ampere and newer GPUs.
        depth_tol, normal_tol = (2.5e-4, 3e-3) if backend == "cuda" else (1e-5, 2e-4)
        np.testing.assert_allclose(np.load(path / "depth.npy"), depth, atol=depth_tol)
        np.testing.assert_allclose(
            np.load(path / "normal.npy"), normal, atol=normal_tol
        )
        np.testing.assert_array_equal(
            np.asarray(Image.open(path / "mask.png")), mask * 255
        )
        np.testing.assert_allclose(
            np.load(path / "points.npy")[:, :, 2:], depth, atol=depth_tol
        )
        intrinsics = np.array(json.loads((path / "intrinsics.json").read_text()))
        np.testing.assert_allclose(
            intrinsics[:2, 2], [image.shape[1] / 2, image.shape[0] / 2]
        )
        if session_test:
            file.seek(0)
            write_gguf(file, {"encoder.backbone.pos_embed": torch.ones(1)})
            file.truncate()
            file.flush()
            failed = subprocess.run(args, pass_fds=[file.fileno()], capture_output=True)
            assert failed.returncode == 1 and b"incompatible tensor" in failed.stderr, (
                failed.stderr
            )
            Image.fromarray(image).save(path / "in.jpg")
            args[4] = str(path / "in.jpg")
            failed = subprocess.run(args, pass_fds=[file.fileno()], capture_output=True)
            assert failed.returncode == 1 and b"incompatible tensor" in failed.stderr, (
                failed.stderr
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
