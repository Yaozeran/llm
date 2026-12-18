import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import tiktoken
import torch

from model import GPT


@dataclass
class SamplingConfig:
    checkpoint: Path = Path(__file__).resolve().parents[1] / "gpt.pt"
    num_samples: int = 1
    temperature: float = 0.8
    top_k: int = 200
    seed: int = 1337


config = SamplingConfig()


def main():
    parser = argparse.ArgumentParser(description="Generate a continuation using GPT.")
    parser.add_argument("prompt", nargs="?", default="\n")
    parser.add_argument("--new-tokens", type=int, default=500)
    args = parser.parse_args()
    if not args.prompt:
        parser.error("prompt must be nonempty")
    if args.new_tokens < 1:
        parser.error("--new-tokens must be positive")
    if min(config.num_samples, config.top_k) < 1:
        raise SystemExit("num_samples and top_k must be positive")
    if not math.isfinite(config.temperature) or config.temperature <= 0:
        raise SystemExit("temperature must be finite and positive")
    if not config.checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {config.checkpoint}")

    torch.manual_seed(config.seed)
    model = GPT.from_pretrained(config.checkpoint)
    encoding = tiktoken.get_encoding("gpt2")
    ids = encoding.encode(args.prompt, allowed_special={"<|endoftext|>"})
    inputs = torch.tensor([ids], dtype=torch.long)

    for sample in range(config.num_samples):
        if sample:
            print("---------------")
        output = model.generate(inputs, args.new_tokens, config.temperature, config.top_k)
        print(encoding.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
