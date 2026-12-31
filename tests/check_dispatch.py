import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def task_names(path, declaration):
    source = (root / path).read_text()
    table = source.split(declaration, 1)[1].split("};", 1)[0]
    names = re.findall(r'"([a-z]+\.[a-z_0-9]+)"', table)
    if not names or len(names) != len(set(names)):
        raise SystemExit(f"{path}: empty or duplicate task names")
    return set(names)


defined = task_names("src/core/api.cpp", "TaskInfo tasks[]")
tested = task_names("tests/api.c", "char *tasks[]")
if defined != tested:
    raise SystemExit(f"Update check_inputs in tests/api.c for {sorted(defined ^ tested)}")

first_output = re.compile(r"\bimaging_result_name\s*\([^,]+,\s*0[uUlL]*\s*\)")
for path in (root / "tools/cli").rglob("*"):
    if path.suffix in {".cpp", ".hpp"}:
        source = path.read_text()
        match = first_output.search(source)
        if match:
            line = source.count("\n", 0, match.start()) + 1
            raise SystemExit(f"{path}:{line}: dispatch on task and enumerate result names")
