import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co/shiwano/sam3-gguf"


def clips():
    from benchmark_sam3_multiplex import traffic

    for n in (1, 16, 17):
        yield str(n), traffic(n, 4)
    frames = traffic(17, 18)
    for i in range(18):
        if i < 4:
            frames[i].paste("gray", (672, 336, 840, 504))
        if 7 <= i <= 8:
            frames[i].paste("gray", (0, 0, 168, 168))
        if i >= 10:
            frames[i].paste("gray", (168, 0, 336, 168))
    yield "change", frames


def reference(directory):
    import torch
    from benchmark_sam3_multiplex import (
        build_sam3_multiplex_video_predictor,
        checkpoint,
    )

    torch.set_num_threads(4)
    model = build_sam3_multiplex_video_predictor(
        checkpoint_path=str(checkpoint), max_num_objects=32, use_fa3=False
    ).model
    with torch.inference_mode():
        for name, frames in clips():
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-s", "1008x1008",
                 "-pix_fmt", "rgb24", "-i", "-", "-c:v", "ffv1", directory / f"{name}.mkv"],
                input=b"".join(im.tobytes() for im in frames), check=True,
            )
            state = model.init_state(frames)
            model.add_prompt(state, 0, text_str="car")
            count = 0
            for i, out in model.propagate_in_video(state, 0, is_last_batch=True):
                assert i == count
                np.savez_compressed(directory / f"{name}-{i}.npz",
                                    ids=out["out_obj_ids"], scores=out["out_probs"],
                                    masks=out["out_binary_masks"])
                count += 1
            assert count == len(frames)


def compare(args, directory, name):
    precision = "f16" if args.f16 else "f32"
    weights = models / f"sam3.1-video-{precision}.gguf"
    length = 18 if name == "change" else 4
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        dest = Path(temp)
        command = [
            args.cli, "--backend", args.backend,
            "-m", weights, "-i", directory / f"{name}.mkv",
            "--track", "--text", "car", "-o", dest,
            "--benchmark", str(length),
            "--grounding-batch", str(args.batch),
            "--history", str(args.history),
        ]
        if args.measure:
            from benchmark import measure

            measure(command, args.backend == "cuda")
        else:
            subprocess.run(command, check=True)
        evaluate(dest, directory, name, length, precision)


def evaluate(dest, directory, name, length, precision):
    output = json.loads((dest / "tracks.json").read_text())
    assert [f["frame"] for f in output] == list(range(length))
    ious, errors = [], []
    mapping = {}
    missing = extra = total = 0
    visible_ious = []
    exited = None
    for i, frame in enumerate(output):
        tracks = frame["tracks"]
        ids = [t["track_id"] for t in tracks]
        assert ids == sorted(set(ids))
        with np.load(directory / f"{name}-{i}.npz") as ref:
            expected = ref["ids"].tolist()
            total += len(expected)
            masks = ref["masks"]
            if name == "change" and i == 0:
                exited = int(masks[:, :168, 168:336].sum(axis=(1, 2)).argmax())
                exited = expected[exited]
            absent = {exited} if i >= 10 and exited is not None else set()
            tracked = set()
            for t in tracks:
                with Image.open(dest / t["mask"]) as image:
                    mask = np.asarray(image)
                assert mask.shape == (1008, 1008)
                assert np.all((mask == 0) | (mask == 255))

                def iou(j):
                    union = np.logical_or(mask, masks[j]).sum()
                    return np.logical_and(mask, masks[j]).sum() / union

                key = t["track_id"]
                if key not in mapping:
                    available = [j for j, target in enumerate(expected) if target not in mapping.values()]
                    if available:
                        j = max(available, key=iou)
                        if iou(j) >= 0.5:
                            mapping[key] = expected[j]
                if mapping.get(key) not in expected:
                    assert mapping.get(key) in absent
                    extra += 1
                    continue
                j = expected.index(mapping[key])
                ious.append(iou(j))
                tracked.add(mapping[key])
                if mapping[key] not in absent:
                    visible_ious.append(ious[-1])
                errors.append(abs(t["score"] - float(ref["scores"][j])))
            assert set(expected) - tracked <= absent
            missing += len(set(expected) - tracked)
    assert ious
    print(name, precision, "ID mapping", mapping, "missing/extra/total", missing, extra, total,
          "mean/min IoU", np.mean(ious), min(ious), "max score error", max(errors), flush=True)
    assert len(mapping) == (17 if name == "change" else int(name))
    print("visible mean/min IoU", np.mean(visible_ious), min(visible_ious), flush=True)
    assert min(visible_ious) > 0.85 and max(errors) < 0.1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--history", type=int, default=16)
    parser.add_argument("--case", action="append", choices=("1", "16", "17", "change"))
    args = parser.parse_args()
    directory = root / "tests/reference/sam3.1-video"
    directory.mkdir(parents=True, exist_ok=True)
    if args.reference:
        reference(directory)
        return
    args.cli = args.cli or root / "build" / args.backend / "imaging-cli"
    for name in args.case or ["1", "16", "17", "change"]:
        compare(args, directory, name)


if __name__ == "__main__":
    main()
