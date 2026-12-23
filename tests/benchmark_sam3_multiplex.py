import gc
import json
from pathlib import Path
from time import perf_counter

import sam3
import torch
from PIL import Image, ImageDraw
from sam3.model_builder import build_sam3_multiplex_video_predictor

root = Path(__file__).resolve().parents[1]
checkpoint = (
    root.parent / "ggen/models/huggingface.co/facebook/sam3.1/sam3.1_multiplex.pt"
)


def traffic(objects, length):
    with Image.open(
        root / "tests/upstream/moge/example_images/03_Traffic.jpg"
    ) as image:
        crop = image.resize((480, 320)).crop((0, 185, 240, 320))
    mask = Image.new("L", crop.size)
    ImageDraw.Draw(mask).polygon(
        [
            (0, 45),
            (39, 23),
            (130, 18),
            (196, 51),
            (230, 66),
            (225, 105),
            (190, 119),
            (35, 135),
            (0, 81),
        ],
        fill=255,
    )
    car = Image.new("RGB", crop.size, "gray")
    car.paste(crop, mask=mask)
    car = car.resize((144, 81))
    frames = []
    for t in range(length):
        frame = Image.new("RGB", (1008, 1008), "gray")
        for j in range(objects):
            frame.paste(car, (168 * (j % 6) + 4 + t // 2, 168 * (j // 6) + 40))
        frames.append(frame)
    return frames


def timestamp():
    torch.cuda.synchronize()
    return perf_counter()


@torch.inference_mode()
def measure(model, frames, text):
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    state = model.init_state(frames)
    start = timestamp()
    model.add_prompt(state, 0, text_str=text)
    prompt = timestamp()
    counts = []
    ids = set()
    for index, output in model.propagate_in_video(state, 0, is_last_batch=True):
        if index != len(counts):
            raise RuntimeError(f"Expected frame {len(counts)}, got {index}")
        if index == 0:
            first = timestamp()
        obj_ids = output["out_obj_ids"].tolist()
        counts.append(len(obj_ids))
        ids.update(obj_ids)
    end = timestamp()
    if len(counts) != len(frames):
        raise RuntimeError(f"Received {len(counts)} of {len(frames)} frames")
    return dict(
        frames=len(frames),
        objects=[min(counts), max(counts)],
        unique_ids=len(ids),
        buckets=model._count_buckets_in_states(state["sam2_inference_states"]),
        prompt_ms=round((prompt - start) * 1000, 1),
        first_ms=round((first - start) * 1000, 1),
        propagation_ms_per_frame=round((end - prompt) * 1000 / len(frames), 2),
        fps=round(len(frames) / (end - start), 2),
        peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
        end_mib=round(torch.cuda.memory_allocated() / 2**20),
    )


def benchmark_traffic(model):
    measure(model, traffic(17, 32), "car")
    for count in (1, 8, 16, 17, 32):
        frames = traffic(count, 32)
        for trial in range(3):
            result = measure(model, frames, "car")
            print(json.dumps(dict(cars=count, trial=trial, **result)), flush=True)


def benchmark_people(model):
    video = Path(sam3.__file__).resolve().parents[1] / "assets/videos/0001"
    frames = [Image.open(video / f"{i}.jpg").convert("RGB") for i in range(64)]
    for batch in (16, 1):
        model.batched_grounding_batch_size = batch
        measure(model, frames[:32], "person")
        for length in (32, 64):
            result = measure(model, frames[:length], "person")
            print(json.dumps(dict(grounding_batch=batch, **result)), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    predictor = build_sam3_multiplex_video_predictor(
        checkpoint_path=str(checkpoint), max_num_objects=32, use_fa3=False
    )
    benchmark_traffic(predictor.model)
    benchmark_people(predictor.model)
