import argparse
import importlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co"
sys.path.insert(0, str(root))
from scripts.convert.lama import load_state


def pixels(image):
    return torch.from_numpy(np.array(image)).float().permute(2, 0, 1)[None] / 255


def sam(image, directory, run):
    SamModel = importlib.import_module("transformers").SamModel

    w, h = image.size
    scale = 1024 / max(w, h)
    a, b = max(1, int(w * scale + 0.5)), max(1, int(h * scale + 0.5))
    x = pixels(image.resize((a, b), Image.Resampling.BILINEAR))
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    x = F.pad((x - mean) / std, (0, 1024 - a, 0, 1024 - b))
    model = SamModel.from_pretrained(directory, local_files_only=True).eval()
    point = [w // 2, h // 2]
    box = [w // 4, h // 4, w - w // 4, h - h // 4]
    ratios = torch.tensor([a / w, b / h])
    features = model.get_image_embeddings(x)
    for use_box in (True, False):
        options = ["--point", ",".join(map(str, point)), "--negative-point", "0,0"]
        kwargs = {}
        if use_box:
            kwargs["input_boxes"] = torch.tensor([[box]]) * ratios.repeat(2)
            options.extend(["--box", ",".join(map(str, box))])
        logits = model(
            image_embeddings=features,
            input_points=torch.tensor([[[point, [0, 0]]]]) * ratios,
            input_labels=torch.tensor([[[1, 0]]]),
            multimask_output=False,
            **kwargs,
        ).pred_masks[0]
        full = F.interpolate(logits, (1024, 1024), mode="bilinear", align_corners=False)
        expected = (
            F.interpolate(
                full[:, :, :b, :a], (h, w), mode="bilinear", align_corners=False
            )[0, 0].numpy()
            > 0
        )
        actual = np.array(Image.open(run(image, *options) / "mask.png"))
        assert actual.shape == expected.shape and np.isin(actual, [0, 255]).all()
        diff = np.mean(expected != (actual > 0))
        print(f"SAM box={use_box} disagreement={diff:.6f}", flush=True)
        assert diff < 0.01


def sam2(image, directory, run):
    sys.path.insert(0, str(root / "tests/upstream/sam2"))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = build_sam2(
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        directory / "sam2.1_hiera_tiny.pt",
        device="cpu",
        apply_postprocessing=False,
    )
    predictor = SAM2ImagePredictor(model)
    predictor.set_image(np.array(image))
    w, h = image.size
    box = [w // 4, h // 4, w - w // 4, h - h // 4]
    for points, rect in ((True, None), (False, box), (True, box)):
        options = []
        if points:
            options += ["--point", f"{w // 2},{h // 2}", "--negative-point", "0,0"]
        if rect:
            options += ["--box", ",".join(map(str, rect))]
        masks, _, _ = predictor.predict(
            point_coords=np.array([[w // 2, h // 2], [0, 0]]) if points else None,
            point_labels=np.array([1, 0]) if points else None,
            box=np.array(rect) if rect else None,
            multimask_output=False,
        )
        actual = np.array(Image.open(run(image, *options) / "mask.png"))
        assert actual.shape == (h, w) and np.isin(actual, [0, 255]).all()
        diff = np.mean(masks[0] != (actual > 0))
        print(f"SAM 2.1 {points=} {rect=} disagreement={diff:.6f}", flush=True)
        assert diff < 0.01


def siglip(image, directory, run, trace, gguf):
    transformers = importlib.import_module("transformers")
    model = transformers.SiglipModel.from_pretrained(
        directory, local_files_only=True
    ).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        directory, local_files_only=True
    )
    lowercase = importlib.import_module("tokenizers.normalizers").Lowercase()
    texts = [
        "",
        "A PHOTO of a Cat.",
        "白い猫と Café ÉTÉ ΟΣ İ",
        "  a  b\n\t<pad>",
        "猫\U0010ffff",
        " cat" * 70,
    ]
    ids = tokenizer(
        [lowercase.normalize_str(s) for s in texts],
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    ).input_ids
    output = subprocess.check_output([trace, gguf, "--tokenize", *texts], text=True)
    np.testing.assert_array_equal(
        np.fromstring(output, sep=" ", dtype=int).reshape(-1, 64), ids.numpy()
    )

    size = model.config.vision_config.image_size
    x = pixels(image.resize((size, size), Image.Resampling.BILINEAR)) * 2 - 1
    expected = model(input_ids=ids, pixel_values=x)
    actual = np.load(run(image) / "embedding.npy")
    vectors = np.stack(
        [np.load(run(None, "--text", s) / "embedding.npy") for s in texts]
    )
    assert (
        actual.shape == expected.image_embeds[0].shape
        and vectors.shape == expected.text_embeds.shape
    )
    assert abs(np.linalg.norm(actual) - 1) < 1e-5
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    vision = expected.image_embeds[0].numpy() @ actual
    text = (expected.text_embeds.numpy() * vectors).sum(axis=1).min()
    print(f"SigLIP 2 image cosine={vision:.8f} min text cosine={text:.8f}", flush=True)
    assert vision > 0.999 and text > 0.999


def lama(image, directory, run):
    state = load_state(directory / "big-lama/models/best.ckpt")

    def get(name):
        return state["generator.model." + name]

    def activate(x, name):
        return F.relu(
            F.batch_norm(
                x,
                *[
                    get(name + "." + k)
                    for k in ("running_mean", "running_var", "weight", "bias")
                ],
            )
        )

    def conv(x, name, stride=1):
        weight = get(name + ".weight")
        pad = weight.size(-1) // 2
        return F.conv2d(F.pad(x, (pad,) * 4, mode="reflect"), weight, stride=stride)

    def spectral(x, name):
        skip = activate(conv(x, name + ".conv1.0"), name + ".conv1.1")
        freq = torch.fft.rfft2(skip, norm="ortho")
        y = torch.view_as_real(freq).permute(0, 1, 4, 2, 3).flatten(1, 2)
        y = activate(conv(y, name + ".fu.conv_layer"), name + ".fu.bn")
        y = y.unflatten(1, (-1, 2))
        y = torch.fft.irfft2(
            torch.complex(y[:, :, 0], y[:, :, 1]), s=x.shape[2:], norm="ortho"
        )
        return conv(skip + y, name + ".conv2")

    image = image.resize((163, 107))
    mask = np.zeros((107, 163), dtype=np.uint8)
    mask[20:77, 64:103] = 255
    mask[:12, :16] = 1
    rgb = np.array(image)
    padded = np.pad(np.dstack((rgb, mask)), ((0, 5), (0, 5), (0, 0)), mode="symmetric")
    x = torch.tensor(padded).float().permute(2, 0, 1)[None]
    holes = (x[:, 3:] > 0).float()
    x = torch.cat([x[:, :3] / 255 * (1 - holes), holes], 1)
    for i in range(1, 4):
        x = activate(conv(x, f"{i}.ffc.convl2l", 1 if i == 1 else 2), f"{i}.bn_l")
    local = activate(conv(x, "4.ffc.convl2l", 2), "4.bn_l")
    glob = activate(conv(x, "4.ffc.convl2g", 2), "4.bn_g")
    for i in range(5, 23):
        left, right = local, glob
        for j in (1, 2):
            p = f"{i}.conv{j}"
            l = conv(local, p + ".ffc.convl2l") + conv(glob, p + ".ffc.convg2l")
            g = conv(local, p + ".ffc.convl2g") + spectral(glob, p + ".ffc.convg2g")
            local, glob = activate(l, p + ".bn_l"), activate(g, p + ".bn_g")
        local, glob = local + left, glob + right
    x = torch.cat([local, glob], 1)
    for i in (24, 27, 30):
        x = F.conv_transpose2d(
            x,
            get(f"{i}.weight"),
            get(f"{i}.bias"),
            stride=2,
            padding=1,
            output_padding=1,
        )
        x = activate(x, str(i + 1))
    y = torch.sigmoid(conv(x, "34") + get("34.bias")[:, None, None])
    expected = (y[0, :, :107, :163].permute(1, 2, 0).numpy() * 255).round()

    def inpaint(source, selection, *options):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "mask.png"
            Image.fromarray(selection).save(path)
            result = np.array(
                Image.open(run(source, "--mask", path, *options) / "image.png")
            )
        original = np.array(source)
        assert result.shape == original.shape
        assert np.array_equal(result[selection == 0], original[selection == 0])
        return result

    actual = inpaint(image, mask)
    diff = abs(actual[mask > 0] - expected[mask > 0])
    print(f"LaMa masked MAE={diff.mean():.5f} max={diff.max()}", flush=True)
    assert diff.mean() < 1.0

    def check_crop(selection, box):
        result = inpaint(image, selection, "--crop-padding", "13")
        reference = rgb.copy()
        if box:
            left, top, right, bottom = box
            region = np.s_[top:bottom, left:right]
            reference[region] = inpaint(image.crop(box), selection[region])
        assert np.array_equal(result, reference)

    check_crop(np.zeros_like(mask), None)
    check_crop(np.full_like(mask, 255), (0, 0, 163, 107))
    check_crop(mask, (0, 0, 116, 90))
    mask.fill(0)
    mask[42:53, 39:56] = 1
    mask[-1, -1] = 255
    check_crop(mask, (26, 29, 163, 107))
    mask[-1, -1] = 0
    check_crop(mask, (26, 29, 69, 66))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--f16", action="store_true")
    cases = {
        "lama": (lama, "smartywu/big-lama"),
        "siglip": (siglip, "google/siglip2-base-patch16-256"),
        "sam2": (sam2, "facebook/sam2.1-hiera-tiny"),
        "sam": (sam, "facebook/sam-vit-base"),
    }
    parser.add_argument("--model", choices=cases)
    args = parser.parse_args()
    torch.set_num_threads(8)
    image = Image.open(args.image).convert("RGB")
    for key, (compare, repo) in cases.items():
        if args.model and args.model != key:
            continue
        directory = models / repo
        weights = models / "shiwano/sam2-gguf" if key == "sam2" else directory
        model = weights / f"{directory.name}-{'f16' if args.f16 else 'f32'}.gguf"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.png"

            def run(im, *options):
                if im is not None:
                    im.save(path)
                    options = ("-i", path, *options)
                output = Path(tempfile.mkdtemp(dir=temp))
                subprocess.run(
                    [
                        args.cli,
                        "--backend",
                        args.backend,
                        "-m",
                        model,
                        "-o",
                        output,
                        *options,
                    ],
                    check=True,
                )
                return output

            if key == "siglip":
                siglip(
                    image,
                    directory,
                    run,
                    args.cli.with_name("test-trace" + args.cli.suffix),
                    model,
                )
            else:
                compare(image, directory, run)


if __name__ == "__main__":
    main()
