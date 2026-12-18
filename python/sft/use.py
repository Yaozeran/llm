import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import tiktoken
import torch

from prepare import format_prompt


PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PYTHON_DIR / "pre-train"))
from model import GPT
from llama_sft import LlamaSFT, load_llama
from train import MODEL_CHOICES, encode_prompt, sft_output


@dataclass
class SamplingConfig:
    checkpoint: Path = PYTHON_DIR / "gpt-sft.pt"
    weak_checkpoint: Path = PYTHON_DIR / "gpt-weak-long-sft.pt"
    num_samples: int = 1
    temperature: float = 0.8
    top_k: int = 200
    seed: int = 1337


config = SamplingConfig()


def generate_answer(model, encoding, inputs, new_tokens, temperature, top_k):
    if isinstance(model, LlamaSFT):
        output = model.generate(inputs, new_tokens, temperature, top_k)
        answer = output[0, inputs.size(1):].tolist()
        if encoding.eot_token in answer:
            answer = answer[:answer.index(encoding.eot_token)]
        return encoding.decode(answer).lstrip()

    answer = []
    for _ in range(new_tokens):
        inputs = model.generate(inputs, 1, temperature, top_k)
        token = inputs[0, -1].item()
        if token == encoding.eot_token:
            break
        answer.append(token)
    return encoding.decode(answer).lstrip()


def load_inference_model(model_name, checkpoint):
    if model_name == "gpt":
        model = GPT.from_pretrained(checkpoint)
        return model, tiktoken.get_encoding("gpt2"), model.config.block_size
    model, encoding = load_llama(model_name, adapter_path=checkpoint)
    return model, encoding, model.context_length


def main():
    parser = argparse.ArgumentParser(description="Answer an instruction using the SFT checkpoint.")
    parser.add_argument("--model", choices=MODEL_CHOICES, default="gpt")
    parser.add_argument("prompt", help="Question or instruction")
    parser.add_argument("--input", default="", help="Optional context for the instruction")
    parser.add_argument("--new-tokens", type=int, default=500)
    parser.add_argument("--weak", action="store_true", help="Use the five-question SFT checkpoint")
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("prompt must be nonempty")
    if args.new_tokens < 1:
        parser.error("--new-tokens must be positive")
    if min(config.num_samples, config.top_k) < 1:
        raise SystemExit("num_samples and top_k must be positive")
    if not math.isfinite(config.temperature) or config.temperature <= 0:
        raise SystemExit("temperature must be finite and positive")
    if args.weak and args.model != "gpt":
        parser.error("--weak is only available with --model gpt")
    if args.model == "gpt":
        checkpoint = config.weak_checkpoint if args.weak else config.checkpoint
        required_file = checkpoint
    else:
        checkpoint = sft_output(args.model)
        required_file = checkpoint / "adapter_model.safetensors"
    top_k = 1 if args.weak else config.top_k
    if not required_file.is_file():
        trainer = "weak_train.py" if args.weak else "train.py"
        parser.error(f"checkpoint not found: {required_file}. Run sft/{trainer} first.")

    torch.manual_seed(config.seed)
    model, encoding, context_length = load_inference_model(args.model, checkpoint)
    prompt = format_prompt({"instruction": args.prompt, "input": args.input})
    ids = encode_prompt({"prompt": prompt}, encoding)
    if len(ids) > context_length:
        parser.error(f"formatted prompt exceeds model context ({context_length} tokens)")
    inputs = torch.tensor([ids], dtype=torch.long)

    for sample in range(config.num_samples):
        if sample:
            print("---------------")
        print(generate_answer(model, encoding, inputs, args.new_tokens, config.temperature, top_k))


if __name__ == "__main__":
    main()
