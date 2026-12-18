import argparse
import json
from pathlib import Path


ALPACA_PATH = (
    Path(__file__).resolve().parents[2]
    / "libs"
    / "refs"
    / "stanford_alpaca"
    / "alpaca_data.json"
)
OUTPUT_PATH = Path(__file__).resolve().with_name("alpaca_chat.jsonl")

PROMPT_DICT = {
    "prompt_input": (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:"
    ),
    "prompt_no_input": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:"
    ),
}


def format_prompt(row: dict[str, str]) -> str:
    template = PROMPT_DICT["prompt_input" if row.get("input", "") else "prompt_no_input"]
    return template.format_map(row)


def format_example(row: dict[str, str]) -> dict[str, str]:
    return {
        "prompt": format_prompt(row),
        "answer": row["output"],
    }


def main():
    parser = argparse.ArgumentParser(description="Format Alpaca prompts and answers as JSONL.")
    parser.add_argument("--input", type=Path, default=ALPACA_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must be different from --input")

    with args.input.open(encoding="utf-8") as source:
        rows = json.load(source)[:args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(format_example(row), ensure_ascii=False) + "\n")
    print(f"Saved {len(rows):,} examples to {args.output}")


if __name__ == "__main__":
    main()
