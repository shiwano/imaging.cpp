import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

root = Path(__file__).resolve().parents[1]
hf = root.parent / "ggen/models/huggingface.co"
checkpoint = hf / "yzd-v/DWPose/dw-ll_ucoco_384.pth"
sys.path.insert(0, str(root))
from scripts.convert.dwpose import load_checkpoint, load_rtmw


def predict(state, x):
    def conv(x, name, stride=1, groups=1, activation=F.silu):
        weight = state[name + ".conv.weight"]
        y = F.conv2d(
            x, weight, stride=stride, padding=weight.shape[-1] // 2, groups=groups
        )
        args = [
            state[name + ".bn." + k]
            for k in ("running_mean", "running_var", "weight", "bias")
        ]
        return activation(F.batch_norm(y, *args))

    def csp(x, prefix, count=2, residual=False):
        y = conv(x, prefix + "main_conv")
        for j in range(count):
            block = prefix + f"blocks.{j}."
            z = conv(y, block + "conv1")
            z = conv(z, block + "conv2.depthwise_conv", groups=z.shape[1])
            z = conv(z, block + "conv2.pointwise_conv")
            y = y + z if residual else z
        return torch.cat([y, conv(x, prefix + "short_conv")], 1)

    features = []
    for i in range(3):
        x = conv(x, f"backbone.stem.{i}", 2 if i == 0 else 1)
    blocks = (2, 4, 4, 2) if x.shape[1] == 48 else (3, 6, 6, 3)
    for i, count in enumerate(blocks, 1):
        stage = f"backbone.stage{i}."
        x = conv(x, stage + "0", 2)
        if i == 4:
            y = conv(x, stage + "1.conv1")
            pools = [F.max_pool2d(y, k, 1, k // 2) for k in (5, 9, 13)]
            x = conv(torch.cat([y, *pools], 1), stage + "1.conv2")
        prefix = stage + ("2." if i == 4 else "1.")
        x = csp(x, prefix, count, i != 4)
        fc = prefix + "attention.fc."
        gate = F.conv2d(
            x.mean((2, 3), keepdim=True), state[fc + "weight"], state[fc + "bias"]
        )
        x = conv(x * F.hardsigmoid(gate), prefix + "final_conv")
        features.append(x)

    rtmw = "head.mlp2.1.weight" in state

    def norm(x, name):
        rms = x.norm(dim=-1, keepdim=True) * x.shape[-1] ** -0.5
        denom = rms + 1e-5 if rtmw else rms.clamp(min=1e-5)
        return x / denom * state["head." + name + ".g"]

    if rtmw:
        inner = [features[-1]]
        for i, skip in enumerate(reversed(features[1:3])):
            inner[0] = conv(inner[0], f"neck.reduce_layers.{i}")
            up = F.interpolate(inner[0], scale_factor=2, mode="nearest")
            prefix = f"neck.top_down_blocks.{i}."
            joined = csp(torch.cat([up, skip], 1), prefix)
            inner.insert(0, conv(joined, prefix + "final_conv"))
        outputs = [inner[0]]
        for i, skip in enumerate(inner[1:]):
            down = conv(outputs[-1], f"neck.downsamples.{i}", 2)
            prefix = f"neck.bottom_up_blocks.{i}."
            joined = csp(torch.cat([down, skip], 1), prefix)
            outputs.append(conv(joined, prefix + "final_conv"))
        top = conv(outputs[2], "head.final_layer", activation=F.relu)
        dec = conv(F.pixel_shuffle(outputs[2], 2), "head.conv_dec", activation=F.relu)
        bottom = conv(
            torch.cat([dec, outputs[1]], 1), "head.final_layer2", activation=F.relu
        )
        a = F.linear(norm(top.flatten(2), "mlp.0"), state["head.mlp.1.weight"])
        b = F.linear(norm(bottom.flatten(2), "mlp2.0"), state["head.mlp2.1.weight"])
        x = torch.cat([a, b], 2)
    else:
        x = F.conv2d(
            x,
            state["head.final_layer.weight"],
            state["head.final_layer.bias"],
            padding=3,
        )
        x = F.linear(norm(x.flatten(2), "mlp.0"), state["head.mlp.1.weight"])
    uv = F.silu(F.linear(norm(x, "gau.ln"), state["head.gau.uv.weight"]))
    u, v, base = uv.split((512, 512, 128), -1)
    q, k = (
        base.unsqueeze(2) * state["head.gau.gamma"] + state["head.gau.beta"]
    ).unbind(2)
    kernel = F.relu(q @ k.transpose(1, 2) / 128**0.5).square()
    x = x * state["head.gau.res_scale.scale"] + F.linear(
        u * (kernel @ v), state["head.gau.o.weight"]
    )
    return [F.linear(x, state[f"head.cls_{axis}.weight"]).numpy() for axis in "xy"]


def reference(state, rgb, box, net=None):
    x0, y0, x1, y1 = box
    center = np.array([x0 + x1, y0 + y1]) / 2
    size = (192, 256) if state["head.cls_x.weight"].shape[0] == 384 else (288, 384)
    half = np.array(size) / 2
    scale = max((x1 - x0) / size[0], (y1 - y0) / size[1]) * 1.25
    matrix = np.column_stack((np.eye(2) / scale, half - center / scale))
    image = cv2.warpAffine(rgb, matrix, size)
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    image = (image - mean) / std
    batch = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
    xy = predict(state, torch.from_numpy(batch))
    if net is not None:
        net.setInput(batch)
        for a, b in zip(xy, net.forward(["simcc_x", "simcc_y"]), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)
            print("ONNX max error", np.abs(a - b).max())
    score = np.minimum(*(v.max(-1) for v in xy))[0]
    points = np.stack([v.argmax(-1)[0] for v in xy], -1)
    points[score <= 0] = -1
    if "head.mlp2.1.weight" in state:
        score = np.clip(score / 8, 0, 1)
    return np.column_stack(((points / 2 - half) * scale + center, score))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    variant = parser.add_mutually_exclusive_group()
    parser.add_argument("--onnx", action="store_true")
    variant.add_argument("--rtmw", action="store_true")
    variant.add_argument("--rtmpose", action="store_true")
    args = parser.parse_args()
    if args.onnx and args.rtmw:
        parser.error("--onnx requires DWPose or RTMPose")
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    source = checkpoint
    if args.rtmpose:
        family = "rtmpose"
        source = (
            hf.parent
            / "download.openmmlab.com/mmpose/v1/projects/rtmposev1"
            / "rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth"
        )
        state = load_checkpoint(source, rtmpose=True)
    elif args.rtmw:
        family = "rtmw"
        state = load_rtmw(hf / "akore/rtmw-l-384x288/model.safetensors")
    else:
        family = "dwpose"
        state = load_checkpoint(checkpoint)
    net = (
        cv2.dnn.readNetFromONNX(str(source.with_suffix(".onnx"))) if args.onnx else None
    )
    precision = "f16" if args.f16 else "f32"
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    arch = "rtmpose-m-256" if args.rtmpose else f"{family}-l-384"
    model = hf / f"shiwano/{family}-gguf/{arch}-{precision}.gguf"
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f"Cannot read input image: {args.image}")
    h, w = image.shape[:2]
    boxes = [(0, 0, w, h), (w // 5, 0, w - w // 5, h)]
    expected = np.stack(
        [reference(state, image[:, :, ::-1], box, net) for box in boxes]
    )
    dest = root / "tests/reference" / f"{family}-{args.backend}-{precision}"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.png"
        cv2.imwrite(str(path), image)
        cmd = [
            cli,
            "-m",
            model,
            "-i",
            path,
            "--backend",
            args.backend,
            "--threads",
            "8",
        ]
        for box in boxes:
            cmd.extend(["--box", ",".join(map(str, box))])
        subprocess.run([*cmd, "-o", tmp], check=True)
        data = (Path(tmp) / "poses.json").read_text()
        actual = np.array([p["keypoints"] for p in json.loads(data)])
        canvas = cv2.imread(str(Path(tmp) / "openpose.png"))
        assert canvas is not None and canvas.shape == image.shape
        drawn = np.concatenate((actual[:, :17], actual[:, 23:]), axis=1)
        inside = ((drawn[:, :, :2] >= 0) & (drawn[:, :, :2] < [w, h])).all(axis=-1)
        if (inside & (drawn[:, :, 2] > 0.3)).any():
            assert canvas.any()
        if not (drawn[:, :, 2] > 0.3).any():
            assert not canvas.any()
        cv2.imwrite(str(dest / "openpose.png"), canvas)
        (dest / "poses.json").write_text(data)
    np.save(dest / "reference.npy", expected)
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    errors = np.abs(actual - expected)
    visible = expected[:, :, 2] > 0.3
    coords = errors[visible, :2]
    print(
        args.backend,
        precision,
        "visible",
        len(coords),
        "xy MAE",
        coords.mean() if coords.size else 0,
        "max",
        coords.max(initial=0),
        "score max",
        errors[:, :, 2].max(),
    )
    for part, indices in (("face", slice(23, 91)), ("hands", slice(91, 133))):
        subset = errors[:, indices, :2][visible[:, indices]]
        if subset.size:
            print(part, len(subset), "xy MAE", subset.mean())
    assert errors[:, :, 2].max() < 0.02
    assert not coords.size or coords.mean() < max(h, w) * 0.002


if __name__ == "__main__":
    main()
