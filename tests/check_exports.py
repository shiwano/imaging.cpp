"""Compare shared library exports with the public imaging.h functions."""

import argparse
import re
import subprocess
import sys
from pathlib import Path


def exported(library):
    if sys.platform == "win32":
        output = subprocess.check_output(["dumpbin", "/exports", library]).decode(
            errors="replace"
        )
        return set(re.findall(r"^\s*\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(\S+)", output, re.M))
    if sys.platform == "darwin":
        output = subprocess.check_output(["nm", "-gUj", library], text=True)
        return {name.removeprefix("_") for name in output.splitlines()}
    output = subprocess.check_output(["nm", "-D", "--defined-only", library], text=True)
    return {line.split()[-1] for line in output.splitlines() if line.strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    header = Path(__file__).resolve().parents[1] / "include/imaging.h"
    expected = set(
        re.findall(r"^IMAGING_API .*?\b(imaging_\w+)\(", header.read_text(), re.M)
    )
    actual = exported(args.library)
    if not expected or actual != expected:
        raise SystemExit(
            f"missing={sorted(expected - actual)} unexpected={sorted(actual - expected)}"
        )
    print(f"{args.library}: {len(actual)} public functions")


if __name__ == "__main__":
    main()
