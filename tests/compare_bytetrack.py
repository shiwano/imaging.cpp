"""Compare per-frame IDs and filtered boxes on identical detections."""

import argparse
import ctypes as c
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co/shiwano/rf-detr-gguf"

# Load the tracker without importing the YOLOX detector.
yolox = ModuleType("yolox")
yolox.__path__ = [str(root / "tests/upstream/bytetrack/yolox")]
sys.modules["yolox"] = yolox
setattr(np, "float", float)
byte_tracker = importlib.import_module("yolox.tracker.byte_tracker")


class Detection(c.Structure):
    _fields_ = [(k, c.c_int) for k in ("x0", "y0", "x1", "y1", "label")] + [
        ("score", c.c_float)
    ]


class Track(c.Structure):
    _fields_ = [("id", c.c_int), ("label", c.c_int)] + [
        (k, c.c_float) for k in ("x0", "y0", "x1", "y1", "score")
    ]


def scenarios(threshold, buffer):
    def box(x, score=0.9, label=1):
        return Detection(x, 10, x + 40, 90, label, score)

    start = np.float32(threshold + 0.1)
    below = np.nextafter(start, np.float32(0))
    yield "thresholds", [[box(10, float(start)), box(90, float(below))], [box(10, threshold)]]
    yield "at_limit", [[box(10)]] + [[]] * buffer + [[box(10)]]
    yield "over_limit", [[box(10)]] + [[]] * (buffer + 1) + [[box(10)]]

    yield (
        "crossing",
        [sorted([box(5 * i), box(98 - 5 * i)], key=lambda d: d.x0) for i in range(20)],
    )
    yield "occlusion", [[box(10)], [box(12, 0.3)], [], [], [box(17, 0.3)], [box(19)]]
    yield "empty", [[], [], [box(20, 0.55)], [box(20)], [box(20)]]
    yield "exit", [[box(10)], [box(5)], [box(0)]] + [[]] * 35 + [[box(0)]] * 2
    if buffer > 0:
        yield "classes", [[box(20, label=2), box(20)], [box(20, label=2)], [box(20)]]
    yield "low_floor", [[box(10)], [box(10, 0.1)]]


def compare(lib, session, name, frames, threshold, buffer):
    assert lib.imaging_session_reset_tracks(session) == 0
    byte_tracker.BaseTrack._count = 0
    args = SimpleNamespace(
        track_thresh=threshold, match_thresh=0.8, track_buffer=buffer, mot20=False
    )
    refs = {
        label: byte_tracker.BYTETracker(args)
        for label in sorted({d.label for f in frames for d in f})
    }
    result = []
    ids = {}
    for index, frame in enumerate(frames):
        expected = {}
        for label, ref in refs.items():
            rows = [
                [d.x0, d.y0, d.x1, d.y1, d.score] for d in frame if d.label == label
            ]
            data = np.array(rows, dtype=np.float32).reshape(-1, 5)
            for t in ref.update(data, (100, 160), (100, 160)):
                expected[t.track_id] = [label, *t.tlbr.astype(np.float32), t.score]
        out, n = c.POINTER(Track)(), c.c_size_t()
        data = (Detection * len(frame))(*frame)
        status = lib.imaging_session_update_tracks(
            session, data, len(frame), c.byref(out), c.byref(n)
        )
        assert status == 0
        actual = {
            t.id: [t.label, t.x0, t.y0, t.x1, t.y1, t.score] for t in out[: n.value]
        }
        if name == "over_limit" and index == len(frames) - 1:
            # Upstream keeps expired tracks in lost_stracks for another association.
            assert list(expected) == [1] and n.value == 0, (index, actual, expected)
            result.append(b"")
            continue
        assert n.value == len(actual) == len(expected), (index, actual, expected)
        # New IDs follow detection order in C++ and class order in the reference.
        new = sorted(actual.keys() - set(ids.values()), key=lambda k: (actual[k][0], k))
        fresh = sorted(expected.keys() - ids.keys(), key=lambda k: (expected[k][0], k))
        ids.update(zip(fresh, new, strict=True))
        for key in expected:
            np.testing.assert_allclose(
                actual[ids[key]], expected[key], atol=1e-5, rtol=0
            )
        result.append(c.string_at(out, n.value * c.sizeof(Track)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    lib = c.CDLL(args.library or root / "build" / args.backend / "libimaging.so")
    lib.imaging_session_set_track_params.argtypes = [c.c_void_p, c.c_float, c.c_int]
    lib.imaging_session_update_tracks.argtypes = [
        c.c_void_p,
        c.POINTER(Detection),
        c.c_size_t,
        c.POINTER(c.POINTER(Track)),
        c.POINTER(c.c_size_t),
    ]
    lib.imaging_options_create.restype = c.c_void_p
    options = c.c_void_p(lib.imaging_options_create())
    assert lib.imaging_options_set(options, b"backend", args.backend.encode()) == 0
    precision = "f16" if args.f16 else "f32"
    path = models / f"rf-detr-nano-{precision}.gguf"
    baseline = {}
    for _ in range(2):
        model = c.c_void_p()
        assert lib.imaging_model_load(bytes(path), c.byref(model)) == 0
        for _ in range(2):
            session = c.c_void_p()
            assert lib.imaging_session_create(model, options, c.byref(session)) == 0
            for threshold, buffer in [
                (0.5, 30),
                (0.3, 0),
                (0.7, 5),
                (0.3, 60),
                (0.7, 0),
            ]:
                if (threshold, buffer) != (0.5, 30):
                    assert (
                        lib.imaging_session_set_track_params(session, threshold, buffer)
                        == 0
                    )
                for name, frames in scenarios(threshold, buffer):
                    key = (threshold, buffer, name)
                    output = compare(lib, session, name, frames, threshold, buffer)
                    assert output == baseline.setdefault(key, output)
                    assert output == compare(
                        lib, session, name, frames, threshold, buffer
                    )
            lib.imaging_session_free(session)
        lib.imaging_model_free(model)
    lib.imaging_options_free(options)
    for name, output in baseline.items():
        print(name, len(output), "frames checked")


if __name__ == "__main__":
    main()
