import argparse
import subprocess
from pathlib import Path

from tokenizers import Tokenizer

root = Path(__file__).resolve().parents[1]
models = root.parent / "ggen/models/huggingface.co"
prompts = [
    "1" * 29,
    "1" * 30,
    "猫 " * 10,
    "chair",
    "Chair's legs",
    "椅子",
    "赤い車",
    "白い　ねこ。",
    "猫🐱犬",
    "東京タワー１２３",
    "がっこう",
    "か\u3099っこう",
    "ＡＢＣとabc",
    "犬's collar",
    "🧑‍🔧",
    "CAFÉ",
    "CAFE\u0301",
    "İstanbul",
    "ΟΣ",
    "Кошка",
    "한글",
    "한글",
    "قطة ١٢",
    "a\t\n猫\u00a0dog",
    "a\ua7ceb",
    "\ua7d2\ua7d4",
    "a\U00016ea0b",
    "!!<|startoftext|>猫<|endoftext|>",
    "猫<|ENDOFTEXT|>犬",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--model", choices=("sam3", "sam3.1"), default="sam3")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(
        str(models / f"facebook/{args.model}/tokenizer.json")
    )
    tokenizer.no_padding()
    expected = [tokenizer.encode(prompt).ids for prompt in prompts]
    for precision in ("f32", "f16"):
        weights = models / f"shiwano/sam3-gguf/{args.model}-{precision}.gguf"
        lines = subprocess.check_output(
            [args.trace, weights, "--tokenize", *prompts], text=True
        )
        for prompt, ids, line in zip(
            prompts, expected, lines.splitlines(), strict=True
        ):
            actual = list(map(int, line.split()))
            assert actual == ids, (prompt, actual, ids)
        print(precision, len(prompts), "prompts matched")


if __name__ == "__main__":
    main()
