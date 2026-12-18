import argparse
import time
from dataclasses import asdict
from math import ceil, cos, isfinite, pi
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from model import GPT, GPTConfig
from prepare import DATASET_DIRS


DEFAULT_STEPS = 5_000
PEAK_LR = 1e-3
MIN_LR = 1e-4
WARMUP_STEPS = 100
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "gpt.pt"


def learning_rate(step: int, total_steps: int) -> float:
    warmup = min(WARMUP_STEPS, total_steps)
    if step <= warmup:
        return PEAK_LR * step / warmup
    progress = (step - warmup) / (total_steps - warmup)
    return MIN_LR + (PEAK_LR - MIN_LR) * (1 + cos(pi * progress)) / 2


def load_tokens(path: Path, dataset: str) -> np.memmap:
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run prepare.py --dataset {dataset} first.")
    size = path.stat().st_size
    if size < 4 or size % np.dtype(np.uint16).itemsize:
        raise SystemExit(f"Invalid token file: {path}. Rerun prepare.py --dataset {dataset}.")
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(tokens: np.memmap, batch_size: int, block_size: int, *, generator=None):
    starts = torch.randint(len(tokens) - block_size, (batch_size, 1), generator=generator)
    positions = (starts + torch.arange(block_size)).numpy()
    return (
        torch.from_numpy(tokens[positions].astype(np.int64)),
        torch.from_numpy(tokens[positions + 1].astype(np.int64)),
    )


def epoch_batches(tokens: np.memmap, batch_size: int, block_size: int):
    last_target = len(tokens) - 1
    batch_span = batch_size * block_size
    for batch_start in range(0, last_target, batch_span):
        inputs, targets = [], []
        for start in range(batch_start, min(batch_start + batch_span, last_target), block_size):
            end = min(start + block_size, last_target)
            inputs.append(torch.from_numpy(tokens[start:end].astype(np.int64)))
            targets.append(torch.from_numpy(tokens[start + 1:end + 1].astype(np.int64)))
        yield (
            pad_sequence(inputs, batch_first=True),
            pad_sequence(targets, batch_first=True, padding_value=-1),
        )


def initialize_model(checkpoint: Path, block_size: int | None, fresh: bool) -> GPT:
    if not fresh and checkpoint.is_file():
        model = GPT.from_pretrained(checkpoint)
        if block_size is not None and block_size != model.config.block_size:
            raise ValueError(
                f"{checkpoint} uses block size {model.config.block_size}. "
                "Omit --block-size to reuse it, or pass --fresh for a new model."
            )
        print(f"Continuing pretraining from {checkpoint}", flush=True)
        return model

    config = GPTConfig()
    if block_size is not None:
        config.block_size = block_size
    print("Starting pretraining from fresh weights", flush=True)
    return GPT(config)


def save_checkpoint(model: GPT, destination: Path) -> None:
    with NamedTemporaryFile(dir=destination.parent, suffix=".pt.tmp", delete=False) as output:
        partial = Path(output.name)
        try:
            torch.save({"config": asdict(model.config), "model": model.state_dict()}, output)
            output.close()
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)


@torch.inference_mode()
def validation_loss(model: GPT, tokens: np.memmap, batch_size: int, batches: int) -> float:
    generator = torch.Generator().manual_seed(1234)
    model.eval()
    try:
        total = 0.0
        for _ in range(batches):
            inputs, targets = get_batch(tokens, batch_size, model.config.block_size, generator=generator)
            _, loss = model(inputs, targets)
            total += loss.item()
        return total / batches
    finally:
        model.train()


def main():
    parser = argparse.ArgumentParser(description="Train a small GPT on CPU.")
    parser.add_argument("--dataset", choices=DATASET_DIRS, default="shakespeare")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument(
        "--steps", type=int, help=f"Train on this many random batches (default: {DEFAULT_STEPS:,})."
    )
    duration.add_argument("--epochs", type=int, help="Make this many full passes over the training split.")
    parser.add_argument(
        "--batch-size", type=int, default=4, help="Sequences per update (default: %(default)s)."
    )
    parser.add_argument("--block-size", type=int, help="Context length (default: checkpoint or GPTConfig).")
    parser.add_argument("--cooldown-every", type=int, default=100, help="Updates between pauses (default: %(default)s).")
    parser.add_argument("--cooldown-seconds", type=float, default=10, help="Seconds per pause, or 0 to disable (default: %(default)s).")
    parser.add_argument("--eval-every", type=int, default=500, help="Updates between validation checks (default: %(default)s).")
    parser.add_argument("--eval-batches", type=int, default=16, help="Fixed batches per validation check (default: %(default)s).")
    parser.add_argument("--patience", type=int, default=5, help="Checks without sufficient improvement before stopping, or 0 to disable (default: %(default)s).")
    parser.add_argument("--min-delta", type=float, default=0.01, help="Validation loss decrease that resets patience (default: %(default)s).")
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Checkpoint to load if present and update when validation improves (default: gpt.pt).")
    parser.add_argument("--fresh", action="store_true", help="Start from fresh weights.")
    args = parser.parse_args()
    steps = args.steps if args.steps is not None else DEFAULT_STEPS
    epochs = args.epochs if args.epochs is not None else 1
    if min(steps, epochs, args.batch_size) < 1:
        parser.error("steps, epochs, and batch size must be positive")
    if args.block_size is not None and args.block_size < 1:
        parser.error("--block-size must be positive")
    if args.cooldown_every < 1:
        parser.error("--cooldown-every must be positive")
    if not isfinite(args.cooldown_seconds) or args.cooldown_seconds < 0:
        parser.error("--cooldown-seconds must be finite and nonnegative")
    if min(args.eval_every, args.eval_batches) < 1 or args.patience < 0:
        parser.error("eval interval and batch count must be positive, and patience must be nonnegative")
    if not isfinite(args.min_delta) or args.min_delta < 0:
        parser.error("--min-delta must be finite and nonnegative")

    torch.manual_seed(42)
    data_dir = DATASET_DIRS[args.dataset]
    train_tokens = load_tokens(data_dir / "train.bin", args.dataset)
    val_tokens = load_tokens(data_dir / "val.bin", args.dataset)
    try:
        model = initialize_model(args.output, args.block_size, args.fresh)
    except ValueError as error:
        parser.error(str(error))
    config = model.config
    if config.block_size >= min(len(train_tokens), len(val_tokens)):
        parser.error("each split must have more tokens than block size")

    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, betas=(0.9, 0.99))

    if args.epochs is None:
        total_steps = steps
        batches = (get_batch(train_tokens, args.batch_size, config.block_size) for _ in range(steps))
    else:
        total_steps = epochs * ceil((len(train_tokens) - 1) / (args.batch_size * config.block_size))
        batches = (
            batch
            for _ in range(epochs)
            for batch in epoch_batches(train_tokens, args.batch_size, config.block_size)
        )

    print(f"{args.dataset}: {len(train_tokens):,} train tokens, "
          f"{len(val_tokens):,} validation tokens, {total_steps:,} updates", flush=True)
    model.train()
    best_loss = float("inf")
    patience_loss = float("inf")
    stale_checks = 0
    try:
        for step, (inputs, targets) in enumerate(batches, start=1):
            lr = learning_rate(step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(inputs, targets)
            loss.backward()
            optimizer.step()

            if step == 1 or step % 10 == 0 or step == total_steps:
                print(f"step {step}/{total_steps} | train loss {loss.item():.4f}", flush=True)

            if step % args.eval_every == 0 or step == total_steps:
                optimizer.zero_grad(set_to_none=True)
                val_loss = validation_loss(model, val_tokens, args.batch_size, args.eval_batches)
                print(f"step {step}/{total_steps} | validation loss {val_loss:.4f}", flush=True)
                if val_loss < best_loss and isfinite(val_loss):
                    save_checkpoint(model, args.output)
                    best_loss = val_loss
                    print(f"saved {args.output}", flush=True)
                if val_loss < patience_loss and patience_loss - val_loss >= args.min_delta:
                    patience_loss = val_loss
                    stale_checks = 0
                else:
                    stale_checks += 1
                if args.patience and stale_checks >= args.patience and step < total_steps:
                    print(f"Early stopping at step {step} after {stale_checks} validation checks without sufficient improvement.")
                    break

            if args.cooldown_seconds and step < total_steps and step % args.cooldown_every == 0:
                print(f"CPU cooldown for {args.cooldown_seconds:g}s", flush=True)
                time.sleep(args.cooldown_seconds)
    except KeyboardInterrupt:
        if isfinite(best_loss):
            print(f"Stopped. Best validation checkpoint is saved at {args.output}.")
        else:
            print("Stopped before a checkpoint was saved for this run.")
        raise SystemExit(130) from None

    if isfinite(best_loss):
        print(f"Best validation loss: {best_loss:.4f}")
    else:
        raise SystemExit("No finite validation loss was recorded. No checkpoint was saved for this run.")


if __name__ == "__main__":
    main()
