"""Measure CUDA device memory after unloading GGUFs in a single process."""

import argparse
import ctypes as c
import subprocess
import sys
from pathlib import Path


class Image(c.Structure):
    _fields_ = [
        ("data", c.POINTER(c.c_uint8)),
        ("size", c.c_size_t),
        ("stride", c.c_size_t),
        ("width", c.c_int),
        ("height", c.c_int),
        ("format", c.c_int),
    ]


def cuda_memory():
    driver = c.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")

    def check(code):
        if code:
            raise RuntimeError(f"CUDA driver error {code}")

    context = c.c_void_p()
    check(driver.cuInit(0))
    check(driver.cuDevicePrimaryCtxRetain(c.byref(context), 0))
    check(driver.cuCtxSetCurrent(context))

    def used():
        free, total = c.c_size_t(), c.c_size_t()
        check(driver.cuCtxSynchronize())
        check(driver.cuMemGetInfo_v2(c.byref(free), c.byref(total)))
        return (total.value - free.value) / 2**20

    return used


def measure(lib, path, used):
    def check(status):
        if status:
            raise RuntimeError(lib.imaging_last_error().decode())

    width, height = 263, 173
    rgb = (c.c_uint8 * (width * height * 3))()
    mask = (c.c_uint8 * (width * height))()
    for i in range(width * height):
        y, x = divmod(i, width)
        rgb[3 * i : 3 * i + 3] = (x & 255, y, (x ^ y) & 255)
        mask[i] = 255 if 100 < x < 160 and 70 < y < 130 else 0
    image = Image(rgb, len(rgb), width * 3, width, height, 1)
    holes = Image(mask, len(mask), width, width, height, 3)
    options = c.c_void_p(lib.imaging_options_create())
    model, session, request, result = (c.c_void_p() for _ in range(4))
    try:
        check(lib.imaging_options_set(options, b"backend", b"cuda"))
        check(lib.imaging_options_set(options, b"threads", b"16"))
        check(lib.imaging_model_load(bytes(path), c.byref(model)))
        check(lib.imaging_session_create(model, options, c.byref(session)))
        tasks = (
            b"image.estimate",
            b"image.matte",
            b"image.upscale",
            b"image.denoise",
            b"image.deblur",
            b"image.segment",
            b"image.inpaint",
            b"image.embed",
        )
        task = next(t for t in tasks if lib.imaging_model_supports(model, t))
        check(
            lib.imaging_request_create_for_task(task, c.byref(image), c.byref(request))
        )
        if task == b"image.segment":
            check(lib.imaging_request_set_box(request, 37, 18, 200, 145))
        vitmatte = (
            lib.imaging_model_architecture(model) == b"vitmatte-small-composition-1k"
        )
        if task == b"image.inpaint" or vitmatte:
            check(lib.imaging_request_set_mask(request, c.byref(holes)))
        if vitmatte:
            check(lib.imaging_request_set_int(request, b"trimap_radius", 5))
        check(lib.imaging_session_run(session, request, c.byref(result)))
        return used()
    finally:
        lib.imaging_result_free(result)
        lib.imaging_request_free(request)
        lib.imaging_session_free(session)
        lib.imaging_model_free(model)
        lib.imaging_options_free(options)


def device_used():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ]
    )
    return int(output.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    before = device_used()
    lib = c.CDLL(str(args.library.resolve()))
    for kind in ("options", "model", "session", "request", "result"):
        getattr(lib, f"imaging_{kind}_free").restype = None
    lib.imaging_options_create.restype = c.c_void_p
    lib.imaging_model_architecture.restype = c.c_char_p
    lib.imaging_last_error.restype = c.c_char_p
    used = cuda_memory()
    baseline = used()
    device = device_used()
    print(
        f"baseline_mib={baseline:.2f} smi_mib={device} startup_delta_mib={device - before}",
        flush=True,
    )
    for path in args.models:
        for run in (1, 2):
            active = measure(lib, path, used)
            after = used()
            print(
                f"{path.name} run={run} active_delta_mib={active - baseline:.2f} "
                f"unloaded_delta_mib={after - baseline:.2f} smi_unloaded_delta_mib={device_used() - device}",
                flush=True,
            )


if __name__ == "__main__":
    main()
