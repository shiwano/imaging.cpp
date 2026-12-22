import argparse
import importlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

tests = Path(__file__).resolve().parent
models = tests.parents[1] / "ggen/models/huggingface.co"


def video_frames():
    cv2 = importlib.import_module("cv2")
    for video in sorted((tests / "upstream/sam2/demo/data/gallery").glob("*.mp4")):
        stream = cv2.VideoCapture(str(video))
        total = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in range(4):
            stream.set(cv2.CAP_PROP_POS_FRAMES, total * (2 * i + 1) // 8)
            ok, frame = stream.read()
            assert ok
            yield f"{video.stem}-{i}", Image.fromarray(frame[:, :, ::-1])
        stream.release()


def top3(vectors):
    scores = vectors @ vectors.T
    np.fill_diagonal(scores, -np.inf)
    return np.argsort(-scores, axis=1)[:, :3]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--retrieval", choices=("video", "photos"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    precision = "f16" if args.f16 else "f32"
    root = tests / "reference"
    root.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f"dinov2-{args.backend}-{precision}-", dir=root))
    images = {"query": Image.open(args.image).convert("RGB")}
    if args.retrieval == "video":
        images.update(video_frames())
        assert len(images) == 21
    elif args.retrieval == "photos":
        for folder in ("da3/assets/examples/SOH", "moge/example_images"):
            for path in sorted((tests / "upstream" / folder).glob("*.*")):
                if path.resolve() != args.image.resolve():
                    images[path.stem] = Image.open(path).convert("RGB")
        assert len(images) >= 12

    for name, image in images.items():
        image.save(output / f"{name}.png")

    def embed(weights):
        vectors = []
        for name in images:
            path = output / f"{name}.png"
            directory = output / weights.stem / name
            subprocess.run(
                [args.cli, "-m", weights, "-i", path, "-o", directory, "--backend", args.backend],
                check=True,
            )
            vectors.append(np.load(directory / "embedding.npy"))
        return np.stack(vectors)

    transformers = importlib.import_module("transformers")
    source = models / "facebook/dinov2-small"
    processor = transformers.BitImageProcessor.from_pretrained(source, local_files_only=True)
    model = transformers.Dinov2Model.from_pretrained(source, local_files_only=True).eval()
    x = processor(list(images.values()), return_tensors="pt").pixel_values
    expected = F.normalize(model(x).last_hidden_state[:, 0]).numpy()
    actual = embed(models / f"shiwano/dinov2-gguf/dinov2-small-{precision}.gguf")
    assert actual.shape == (len(images), 384) and actual.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=1e-5)
    cosine = (expected * actual).sum(axis=1)
    print(f"DINOv2 cosine={cosine[0]:.8f} min={cosine.min():.8f}")
    assert cosine.min() > 0.999
    if args.retrieval:
        siglip = "siglip2-base-patch16-256"
        other = embed(models / f"google/{siglip}/{siglip}-{precision}.gguf")
        names = np.array(list(images))
        reference, result, baseline = map(top3, (expected, actual, other))
        print("Query | PyTorch | DINOv2 | SigLIP 2")
        for name, a, b, c in zip(names, reference, result, baseline):
            print(name, *(" ".join(names[row]) for row in (a, b, c)), sep=" | ")
        print("Exact top 3:", np.all(reference == result, axis=1).sum())
        print("Top 1 with SigLIP 2:", (result[:, 0] == baseline[:, 0]).sum())
        common = sum(len(set(a) & set(b)) for a, b in zip(result, baseline))
        print("Common with SigLIP 2:", common)


if __name__ == "__main__":
    main()
