import argparse
import subprocess
import sys
from pathlib import Path

tests = Path(__file__).resolve().parent
root = tests.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument(
        "--rf-detr-python", type=Path, default=root / ".venv-rf-detr/bin/python"
    )
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--input-size", type=int, choices=(512, 1024))
    args = parser.parse_args()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    session = cli.with_name("test-session" + cli.suffix)
    precision = ["--f16"] if args.f16 else []
    standard = [args.image, "--cli", cli, "--backend", args.backend]
    matte = [*standard, "--input-size", str(args.input_size or 512)]
    birefnet = [*standard, "--input-size", str(args.input_size or 1024)]
    office = tests / "upstream/moge/example_images/02_Office.jpg"
    cases = [
        ("compare_swinir.py", standard),
        ("compare_matanyone2.py", standard[1:]),
        ("compare_fastdvdnet.py", standard),
        ("compare_git.py", standard),
        ("compare_reconstruction.py", standard),
        ("compare_topiq.py", standard),
        ("compare_ddcolor.py", standard),
        ("compare_dwpose.py", standard),
        ("compare_dwpose.py", [*standard, "--rtmw"]),
        ("compare_dwpose.py", [*standard, "--rtmpose"]),
        ("compare_yunet.py", standard[1:]),
        ("compare_video_depth_anything.py", standard),
        ("compare_video_depth_anything.py", [*standard, "--metric"]),
        ("compare_raft.py", standard[1:]),
        ("compare_rife.py", standard),
        ("compare_sam2_video.py", [*standard[1:], "--frames", "3"]),
        ("compare_transnetv2.py", standard),
        ("compare_rf_detr.py", standard),
        ("compare_sam3.py", [office, *standard[1:]]),
        ("compare_sam3.py", [office, *standard[1:], "--model", "sam3.1"]),
        ("compare_anyline.py", standard),
        ("compare_moge.py", [*standard, "--trace"]),
        ("compare_vitmatte.py", matte),
        ("compare_ben2.py", matte),
        ("compare_ben2.py", [*matte, "--refine-foreground"]),
        ("compare_birefnet.py", birefnet),
        ("compare_birefnet.py", [*birefnet, "--standard"]),
        ("compare_birefnet.py", [*birefnet, "--matting"]),
        ("test_nafnet.py", [cli, args.backend, session, "--real", args.image]),
        ("compare_real_cugan.py", standard),
        ("test_realesrgan.py", [cli, args.backend, session, "--real"]),
        ("compare_dinov2.py", standard),
        ("compare_vision.py", standard),
    ]
    if (tests / "upstream/FGT/FGT/models/model.py").is_file():
        cases.append(
            ("compare_fgt.py", ["--source", tests / "upstream/FGT", *standard[1:]])
        )
    if (tests / "reference/cotracker3/apple.npy").is_file():
        cases.append(("compare_cotracker3.py", standard[1:]))
    if (tests / "reference/videomae/short.mkv.npy").is_file():
        cases.append(("compare_videomae.py", standard[1:]))
    if (tests / "reference/videoprism/video.npy").is_file():
        cases.append(("compare_videoprism.py", standard[1:]))
    if (tests / "reference/sam3.1-video/1-3.npz").is_file():
        cases.append(("compare_sam3_video.py", [*standard[1:], "--case", "1"]))
    library = cli.with_name("libimaging.so")
    if library.is_file():
        cases.append(
            ("compare_bytetrack.py", ["--library", library, "--backend", args.backend])
        )
    for script, options in cases:
        python = (
            args.rf_detr_python
            if script in ("compare_rf_detr.py", "compare_sam3.py")
            else sys.executable
        )
        command = [python, tests / script, *options, *precision]
        print(*command, flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
