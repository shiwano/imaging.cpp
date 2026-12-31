import contextlib
import io
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import regression


def plan(directory):
    args = [
        "regression.py",
        "input.png",
        "--dry-run",
        "--f16",
        "--cli",
        str(directory / "imaging-cli"),
        "--moge3-python",
        sys.executable,
    ]
    output = io.StringIO()
    with (
        patch.object(regression, "tests", directory),
        patch.object(sys, "argv", args),
        patch.object(regression.subprocess, "run") as run,
        contextlib.redirect_stdout(output),
    ):
        regression.main()
    run.assert_not_called()
    return output.getvalue().splitlines()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reference = root / "reference/videoprism"
        reference.mkdir(parents=True)
        missing = plan(root)
        assert any(
            line.startswith("SKIP compare_videoprism.py") and "frames.npy" in line
            for line in missing
        )
        for name in ("video.npy", "frames.npy", "text.npy"):
            (reference / name).touch()
        ready = plan(root)
        assert not any(line.startswith("SKIP compare_videoprism.py") for line in ready)
        assert any(
            "compare_videoprism.py" in line and "--f16" in line for line in ready
        )
        assert any(
            "compare_depth_anything3.py" in line and "--f16" not in line
            for line in ready
        )
        assert any("--moge-3" in line and "--f16" in line for line in ready)
        scripts = {path.name for path in regression.tests.glob("compare_*.py")}
        scripts.remove("compare_sam3_tokens.py")  # Standalone test-trace comparison.
        for lines in (missing, ready):
            listed = set(re.findall(r"\bcompare_\w+\.py\b", "\n".join(lines)))
            assert listed == scripts, (scripts - listed, listed - scripts)
            skipped = sum(line.startswith("SKIP ") for line in lines)
            assert f"planned={len(lines) - skipped - 1} skipped={skipped}" in lines
