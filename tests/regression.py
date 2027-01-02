import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

tests = Path(__file__).resolve().parent
root = tests.parent


@dataclass(frozen=True)
class Case:
    script: str
    options: list[str | Path]
    python: Path = Path(sys.executable)
    requires: tuple[Path, ...] = ()
    both_precisions: bool = False

    def command(self, f16):
        command = [self.python, tests / self.script, *self.options]
        if f16 and not self.both_precisions:
            command.append("--f16")
        return command


def references(directory, *files):
    return tuple(tests / "reference" / directory / name for name in files)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--cli", type=Path)
    parser.add_argument(
        "--rf-detr-python", type=Path, default=root / ".venv-rf-detr/bin/python"
    )
    parser.add_argument(
        "--moge3-python", type=Path, default=root / ".venv-moge3/bin/python"
    )
    parser.add_argument(
        "--face-landmarker-python",
        type=Path,
        default=root / ".venv-face-landmarker/bin/python",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--f16", action="store_true")
    parser.add_argument("--input-size", type=int, choices=(512, 1024))
    args = parser.parse_args()
    cli = args.cli or root / "build" / args.backend / "imaging-cli"
    session = cli.with_name("test-session" + cli.suffix)
    standard = [args.image, "--cli", cli, "--backend", args.backend]
    matte = [*standard, "--input-size", str(args.input_size or 512)]
    birefnet = [*standard, "--input-size", str(args.input_size or 1024)]
    office = tests / "upstream/moge/example_images/02_Office.jpg"
    library = cli.with_name("libimaging.so")
    fgt = tests / "upstream/FGT"
    cases = [
        Case("compare_swinir.py", standard),
        Case("compare_matanyone2.py", standard[1:]),
        Case("compare_fastdvdnet.py", standard),
        Case("compare_git.py", standard),
        Case("compare_depth_anything3.py", standard, both_precisions=True),
        Case("compare_reconstruction.py", standard),
        Case("compare_topiq.py", standard),
        Case("compare_ddcolor.py", standard),
        Case("compare_dwpose.py", standard),
        Case("compare_dwpose.py", [*standard, "--rtmw"]),
        Case("compare_dwpose.py", [*standard, "--rtmpose"]),
        Case(
            "compare_face_landmarker.py",
            standard[1:],
            python=args.face_landmarker_python,
        ),
        Case("compare_yunet.py", standard[1:]),
        Case("compare_video_depth_anything.py", standard),
        Case("compare_video_depth_anything.py", [*standard, "--metric"]),
        Case("compare_raft.py", standard[1:]),
        *(
            Case("compare_raft.py", [*standard[1:], "--sea", size])
            for size in ("s", "m", "l")
        ),
        Case("compare_rife.py", standard),
        Case("compare_sam2_video.py", [*standard[1:], "--frames", "3"]),
        Case("compare_transnetv2.py", standard),
        Case("compare_rf_detr.py", standard, python=args.rf_detr_python),
        Case("compare_sam3.py", [office, *standard[1:]], python=args.rf_detr_python),
        Case(
            "compare_sam3.py",
            [office, *standard[1:], "--model", "sam3.1"],
            python=args.rf_detr_python,
        ),
        Case("compare_anyline.py", standard),
        Case("compare_moge.py", [*standard, "--trace"]),
        Case(
            "compare_moge.py",
            [*standard, "--moge-3"],
            python=args.moge3_python,
            requires=(args.moge3_python,),
        ),
        Case("compare_vitmatte.py", matte),
        Case("compare_ben2.py", matte),
        Case("compare_ben2.py", [*matte, "--refine-foreground"]),
        Case("compare_birefnet.py", birefnet),
        Case("compare_birefnet.py", [*birefnet, "--standard"]),
        Case("compare_birefnet.py", [*birefnet, "--matting"]),
        Case("test_nafnet.py", [cli, args.backend, session, "--real", args.image]),
        Case("compare_real_cugan.py", standard),
        Case("test_realesrgan.py", [cli, args.backend, session, "--real"]),
        Case("compare_dinov2.py", standard),
        Case("compare_vision.py", standard),
        Case(
            "compare_fgt.py",
            ["--source", fgt, *standard[1:]],
            requires=(fgt / "FGT/models/model.py",),
        ),
        Case(
            "compare_cotracker3.py",
            standard[1:],
            requires=references(
                "cotracker3", "apple.npy", "apple.mkv", "occlusion.npy", "occlusion.mkv"
            ),
        ),
        Case(
            "compare_videomae.py",
            standard[1:],
            requires=references(
                "videomae",
                "short.mkv",
                "short.mkv.npy",
                "eating_spaghetti.mp4",
                "eating_spaghetti.mp4.npy",
            ),
        ),
        Case(
            "compare_videoprism.py",
            standard[1:],
            requires=references("videoprism", "video.npy", "frames.npy", "text.npy"),
        ),
        Case(
            "compare_sam3_video.py",
            [*standard[1:], "--case", "1"],
            requires=references(
                "sam3.1-video", "1.mkv", *(f"1-{i}.npz" for i in range(4))
            ),
        ),
        Case(
            "compare_bytetrack.py",
            ["--library", library, "--backend", args.backend],
            requires=(library,),
        ),
    ]
    commands = []
    for case in cases:
        missing = [str(path) for path in case.requires if not path.is_file()]
        if missing:
            print("SKIP", case.script, *case.options, f"(missing {', '.join(missing)})")
        else:
            commands.append(case.command(args.f16))

    print(f"planned={len(commands)} skipped={len(cases) - len(commands)}", flush=True)
    completed = 0
    try:
        for command in commands:
            print(*command, flush=True)
            if not args.dry_run:
                subprocess.run(command, check=True)
                completed += 1
    finally:
        if not args.dry_run:
            print(
                f"passed={completed} skipped={len(cases) - len(commands)}", flush=True
            )


if __name__ == "__main__":
    main()
