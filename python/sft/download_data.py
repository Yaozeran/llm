import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from prepare import format_prompt


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TINY_STORIES = "ReactiveAI/TinyStories-mini-Interaction-SFT"
BABI = "habanoz/babi_qa_en_valid_10k_qa1"
FAIRYTALE = "WorkInTheDark/FairytaleQA"


def write_split(records, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destination.parent, suffix=".part", delete=False
    ) as output:
        partial = Path(output.name)
        try:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
            output.close()
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)
    print(f"Saved {count:,} examples to {destination}", flush=True)


def qa_record(question: str, passage: str, answer: str) -> dict[str, str]:
    return {
        "prompt": format_prompt({"instruction": question, "input": passage}),
        "answer": answer,
    }


def babi_records(rows):
    for row in rows:
        story = row["story"]
        passage = []
        for sentence, answer in zip(story["text"], story["answer"], strict=True):
            if answer:
                yield qa_record(sentence, "\n".join(passage), answer)
            else:
                passage.append(sentence)


def fairytale_records(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            yield qa_record(row["question"], row["story_section"], row["answer1"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and format an SFT dataset.")
    parser.add_argument("--dataset", choices=("tinystories", "babi", "fairytaleqa"), default="tinystories")
    dataset = parser.parse_args().dataset
    if dataset == "tinystories":
        for split, rows in load_dataset(TINY_STORIES).items():
            records = (qa_record(row["query"], "", row["answer"]) for row in rows)
            write_split(records, DATA_DIR / "tinystories-interaction-sft" / f"{split}.jsonl")
    elif dataset == "babi":
        for split, rows in load_dataset(BABI).items():
            write_split(babi_records(rows), DATA_DIR / "babi-qa1" / f"{split}.jsonl")
    else:
        for split, filename in (("train", "train.csv"), ("validation", "valid.csv"), ("test", "test.csv")):
            path = hf_hub_download(repo_id=FAIRYTALE, repo_type="dataset", filename=filename)
            write_split(fairytale_records(Path(path)), DATA_DIR / "fairytaleqa" / f"{split}.jsonl")


if __name__ == "__main__":
    main()
