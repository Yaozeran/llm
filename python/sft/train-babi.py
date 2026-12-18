import argparse
import json
import random
import re
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from prepare import format_prompt
from train import (
    MODEL_CHOICES, PYTHON_DIR, config, encode_example, encode_prompt,
    load_sft_model, save_sft_model, sft_output,
)


DATA_DIR = PYTHON_DIR / "data"
TRAIN_DATA = DATA_DIR / "babi-qa2" / "train.jsonl"
VALIDATION_DATA = DATA_DIR / "babi-qa1" / "validation.jsonl"
MOVE = re.compile(r"(\w+) (?:went to|went back to|journeyed to|travelled to|moved to) the (\w+)\.")
QUESTION = re.compile(r"Where is (\w+)\?")


def read_records(path: Path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def question_and_passage(prompt: str) -> tuple[str, str]:
    instruction = prompt.split("### Instruction:\n", 1)[1]
    question, passage = instruction.split("\n\n### Input:\n", 1)
    return question, passage.removesuffix("\n\n### Response:")


def training_pairs(path, encoding, block_size):
    groups = {}
    for row in read_records(path):
        _, passage = question_and_passage(row["prompt"])
        groups.setdefault(passage, []).append(row)

    pairs = []
    for rows in groups.values():
        if len(rows) != 2 or rows[0]["answer"] == rows[1]["answer"]:
            raise ValueError("Each training passage must have two questions with different answers.")
        first, second = (encode_example(row, encoding, block_size) for row in rows)
        if first is not None and second is not None:
            pairs.append((first, second))
    return pairs, set(groups)


def validation_pairs(path, training_passages, encoding, block_size):
    pairs = []
    seen = set(training_passages)
    for row in read_records(path):
        question, passage = question_and_passage(row["prompt"])
        if passage in seen:
            continue
        person, = QUESTION.fullmatch(question).groups()
        locations = dict(MOVE.fullmatch(sentence).groups() for sentence in passage.splitlines())
        if locations[person] != row["answer"]:
            raise ValueError(f"Reference answer disagrees with the passage for {question}")
        for other, location in locations.items():
            if location == row["answer"]:
                continue
            alternate = {
                "prompt": format_prompt({"instruction": f"Where is {other}?", "input": passage}),
                "answer": location,
            }
            if all(encode_example(example, encoding, block_size) is not None for example in (row, alternate)):
                pairs.append((row, alternate))
                seen.add(passage)
                break
    return pairs


def report_accuracy(model, pairs, encoding, label):
    model.eval()
    correct = paired_correct = 0
    for pair in pairs:
        matches = 0
        for row in pair:
            ids = encode_prompt(row, encoding)
            output = model.generate(torch.tensor([ids]), 8, top_k=1)
            answer = output[0, len(ids):].tolist()
            if encoding.eot_token in answer:
                answer = answer[:answer.index(encoding.eot_token)]
            matches += encoding.decode(answer).strip().lower() == row["answer"].strip().lower()
        correct += matches
        paired_correct += matches == 2
    print(
        f"{label} | individual accuracy {correct}/{2 * len(pairs)} | "
        f"both answers correct {paired_correct}/{len(pairs)}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a local model on paired bAbI questions.")
    parser.add_argument("--model", choices=MODEL_CHOICES, default="gpt")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--eval-pairs", type=int, default=64)
    args = parser.parse_args()
    if min(args.epochs, args.eval_pairs) < 1:
        parser.error("epochs and eval-pairs must be positive")
    required = [TRAIN_DATA, VALIDATION_DATA]
    if args.model == "gpt":
        required.append(config.checkpoint)
    for path in required:
        if not path.is_file():
            parser.error(f"missing {path}")

    torch.manual_seed(42)
    rng = random.Random(42)
    model, encoding = load_sft_model(args.model)
    train, passages = training_pairs(TRAIN_DATA, encoding, config.block_size)
    val = validation_pairs(VALIDATION_DATA, passages, encoding, config.block_size)
    if not train or not val:
        parser.error("both splits need question pairs that fit the configured context")
    val = random.Random(0).sample(val, min(args.eval_pairs, len(val)))
    print(f"Training pairs: {len(train):,} | validation pairs: {len(val):,}", flush=True)

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-5)
    report_accuracy(model, val, encoding, "Before SFT")

    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        for step, pair in enumerate(train, start=1):
            inputs = pad_sequence([x[0] for x, _ in pair], batch_first=True)
            targets = pad_sequence([y[0] for _, y in pair], batch_first=True, padding_value=-1)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(inputs, targets)
            loss.backward()
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == len(train):
                print(f"Epoch {epoch}/{args.epochs} | step {step}/{len(train)} | answer loss {loss.item():.4f}", flush=True)
        report_accuracy(model, val, encoding, f"After epoch {epoch}")

    output = sft_output(args.model, paired=True)
    save_sft_model(model, args.model, output)


if __name__ == "__main__":
    main()
