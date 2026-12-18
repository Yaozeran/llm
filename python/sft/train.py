import argparse
import hashlib
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import tiktoken
import torch
from torch import nn

from download_model import BASE_MODELS
from prepare import OUTPUT_PATH


PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR / "pre-train"))
from model import GPT


MODEL_CHOICES = ("gpt", *BASE_MODELS)


@dataclass
class SFTConfig:
    checkpoint: Path = PYTHON_DIR / "gpt.pt"
    block_size: int = 256


config = SFTConfig()


def encode_example(row, encoding, block_size):
    prompt_ids = encode_prompt(row, encoding)
    answer_ids = encoding.encode_ordinary(" " + row["answer"])
    ids = prompt_ids + answer_ids + [encoding.eot_token]
    if len(ids) - 1 > block_size:
        return None

    # The last prompt position predicts the first answer token.
    targets = [-1] * (len(prompt_ids) - 1) + answer_ids + [encoding.eot_token]
    return torch.tensor([ids[:-1]]), torch.tensor([targets])


def encode_prompt(row, encoding):
    return getattr(encoding, "encode_prompt", encoding.encode_ordinary)(row["prompt"])


def load_splits(path, block_size, encoding=None):
    if encoding is None:
        encoding = tiktoken.get_encoding("gpt2")
    train, val = [], []
    skipped = 0
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            example = encode_example(row, encoding, block_size)
            if example is None:
                skipped += 1
                continue

            # Keep identical prompts in the same split, including case/spacing variants.
            key = " ".join(row["prompt"].lower().split()).encode("utf-8")
            bucket = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % 100
            split = val if bucket < 5 else train
            split.append(example)
    return train, val, skipped


def extend_context(model, block_size):
    old_weight = model.position_embedding.weight
    expanded = nn.Embedding(block_size, model.config.n_embd)
    with torch.no_grad():
        nn.init.normal_(expanded.weight, std=0.02)
        expanded.weight[:old_weight.size(0)].copy_(old_weight)
    model.position_embedding = expanded
    model.config.block_size = block_size


def load_sft_model(model_name):
    if model_name in BASE_MODELS:
        from llama_sft import load_llama

        return load_llama(model_name)
    model = GPT.from_pretrained(config.checkpoint)
    if config.block_size > model.config.block_size:
        extend_context(model, config.block_size)
    return model, tiktoken.get_encoding("gpt2")


def sft_output(model_name, *, paired=False):
    if model_name == "gpt":
        return config.checkpoint.with_name(f"{config.checkpoint.stem}-sft.pt")
    _, base_dir = BASE_MODELS[model_name]
    suffix = "-babi-sft" if paired else "-sft"
    return base_dir.with_name(base_dir.name + suffix)


def save_sft_model(model, model_name, output):
    if model_name in BASE_MODELS:
        model.save_adapter(output)
    else:
        torch.save({"config": asdict(model.config), "model": model.state_dict()}, output)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a local model on SFT examples.")
    parser.add_argument("--model", choices=MODEL_CHOICES, default="gpt")
    parser.add_argument("--data", type=Path, default=OUTPUT_PATH)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, help="Train on this many random examples (default: 100).")
    duration.add_argument("--epochs", type=int, help="Make this many shuffled passes through the training split.")
    args = parser.parse_args()
    steps = args.steps if args.steps is not None else 100
    epochs = args.epochs if args.epochs is not None else 1
    if min(steps, epochs) < 1:
        parser.error("steps and epochs must be positive")
    if config.block_size < 1:
        parser.error("SFTConfig.block_size must be positive")
    checkpoint = config.checkpoint
    output = sft_output(args.model)
    if output.resolve() in (checkpoint.resolve(), args.data.resolve()):
        parser.error("output must be separate from the input checkpoint and dataset")
    if args.model == "gpt" and not checkpoint.is_file():
        parser.error(f"missing checkpoint {checkpoint}. Set the path in SFTConfig.")
    if not args.data.is_file():
        parser.error(f"missing {args.data}. Run python/sft/prepare.py first.")

    torch.manual_seed(42)
    rng = random.Random(42)
    model, encoding = load_sft_model(args.model)

    train, val, skipped = load_splits(args.data, config.block_size, encoding)
    print(f"Train: {len(train):,} | validation: {len(val):,} | too long: {skipped:,}", flush=True)
    if not train or not val:
        parser.error("both splits need examples that fit the configured block size")

    if args.epochs is None:
        total_steps = steps
        examples = (rng.choice(train) for _ in range(steps))
    else:
        total_steps = epochs * len(train)
        examples = (
            example for _ in range(epochs) for example in rng.sample(train, len(train))
        )

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-5)
    model.train()
    for step, (inputs, targets) in enumerate(examples, start=1):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == total_steps:
            print(f"Step {step}/{total_steps} | answer loss {loss.item():.4f}", flush=True)

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for inputs, targets in random.Random(0).sample(val, min(16, len(val))):
            _, loss = model(inputs, targets)
            count = (targets != -1).sum().item()
            total_loss += loss.item() * count
            total_tokens += count
    print(f"Validation answer loss {total_loss / total_tokens:.4f}")

    save_sft_model(model, args.model, output)


if __name__ == "__main__":
    main()
