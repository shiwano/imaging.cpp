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
sys.path.insert(0, str(root / "scripts/convert"))
from dwpose import load_checkpoint


def predict(state, x):
    def conv(x, name, stride=1, groups=1):
        weight = state[name + ".conv.weight"]
        y = F.conv2d(x, weight, stride=stride, padding=weight.shape[-1] // 2, groups=groups)
        args = [state[name + ".bn." + k] for k in ("running_mean", "running_var", "weight", "bias")]
        return F.silu(F.batch_norm(y, *args))

    for i in range(3):
        x = conv(x, f"backbone.stem.{i}", 2 if i == 0 else 1)
    for i, count in enumerate((3, 6, 6, 3), 1):
        stage = f"backbone.stage{i}."
        x = conv(x, stage + "0", 2)
        if i == 4:
            y = conv(x, stage + "1.conv1")
            pools = [F.max_pool2d(y, k, 1, k // 2) for k in (5, 9, 13)]
            x = conv(torch.cat([y, *pools], 1), stage + "1.conv2")
        prefix = stage + ("2." if i == 4 else "1.")
        y = conv(x, prefix + "main_conv")
        for j in range(count):
            block = prefix + f"blocks.{j}."
            z = conv(y, block + "conv1")
            z = conv(z, block + "conv2.depthwise_conv", groups=z.shape[1])
            z = conv(z, block + "conv2.pointwise_conv")
            y = z if i == 4 else y + z
        x = torch.cat([y, conv(x, prefix + "short_conv")], 1)
        fc = prefix + "attention.fc."
        gate = F.conv2d(x.mean((2, 3), keepdim=True), state[fc + "weight"], state[fc + "bias"])
        x = conv(x * F.hardsigmoid(gate), prefix + "final_conv")

    def norm(x, name):
        rms = x.norm(dim=-1, keepdim=True) * x.shape[-1] ** -0.5
        return x / rms.clamp(min=1e-5) * state["head." + name + ".g"]

    x = F.conv2d(x, state["head.final_layer.weight"], state["head.final_layer.bias"], padding=3)
    x = F.linear(norm(x.flatten(2), "mlp.0"), state["head.mlp.1.weight"])
    uv = F.silu(F.linear(norm(x, "gau.ln"), state["head.gau.uv.weight"]))
    u, v, base = uv.split((512, 512, 128), -1)
    q, k = (base.unsqueeze(2) * state["head.gau.gamma"] + state["head.gau.beta"]).unbind(2)
    kernel = F.relu(q @ k.transpose(1, 2) / 128**0.5).square()
    x = x * state["head.gau.res_scale.scale"] + F.linear(u * (kernel @ v), state["head.gau.o.weight"])
    return [F.linear(x, state[f"head.cls_{axis}.weight"]).numpy() for axis in "xy"]


def reference(state, rgb, box, net=None):
    x0, y0, x1, y1 = box
    center = np.array([x0 + x1, y0 + y1]) / 2
    scale = max((x1 - x0) / 288, (y1 - y0) / 384) * 1.25
    matrix = np.column_stack((np.eye(2) / scale, [144, 192] - center / scale))
    image = cv2.warpAffine(rgb, matrix, (288, 384))
    image = (image - np.float32([123.675, 116.28, 103.53])) / np.float32([58.395, 57.12, 57.375])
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
    return np.column_stack(((points / 2 - [144, 192]) * scale + center, score))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--onnx", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    state = load_checkpoint(checkpoint)
    net = cv2.dnn.readNetFromONNX(str(checkpoint.with_suffix(".onnx"))) if args.onnx else None
    precision = "f16" if args.f16 else "f32"
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    model = hf / f"shiwano/dwpose-gguf/dwpose-l-384-{precision}.gguf"
    image = cv2.imread(str(args.image))
    h, w = image.shape[:2]
    boxes = [(0, 0, w, h), (w // 5, 0, w - w // 5, h)]
    expected = np.stack([reference(state, image[:, :, ::-1], box, net) for box in boxes])
    dest = root / "tests/reference" / f"dwpose-{args.backend}-{precision}"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.png"
        cv2.imwrite(str(path), image)
        cmd = [cli, "-m", model, "-i", path, "--backend", args.backend, "--threads", "8"]
        for box in boxes:
            cmd.extend(["--box", ",".join(map(str, box))])
        subprocess.run([*cmd, "-o", tmp], check=True)
        data = (Path(tmp) / "poses.json").read_text()
        actual = np.array([p["keypoints"] for p in json.loads(data)])
        canvas = cv2.imread(str(Path(tmp) / "openpose.png"))
        assert canvas.shape == image.shape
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
    print(args.backend, precision, "visible", len(coords), "xy MAE", coords.mean() if coords.size else 0,
          "max", coords.max(initial=0), "score max", errors[:, :, 2].max())
    assert errors[:, :, 2].max() < 0.02
    assert not coords.size or coords.mean() < max(h, w) * 0.002


if __name__ == "__main__":
    main()
