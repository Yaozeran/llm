import argparse

import torch

from prepare import format_prompt
from use import generate_answer, load_inference_model
from train import MODEL_CHOICES, encode_prompt, sft_output


def main():
    parser = argparse.ArgumentParser(description="Answer a question about a bAbI passage.")
    parser.add_argument("--model", choices=MODEL_CHOICES, default="gpt")
    parser.add_argument("question")
    parser.add_argument("--input", required=True, help="Passage containing the relevant facts")
    parser.add_argument("--new-tokens", type=int, default=8)
    args = parser.parse_args()
    if not args.question.strip() or not args.input.strip():
        parser.error("question and input must be nonempty")
    if args.new_tokens < 1:
        parser.error("--new-tokens must be positive")

    checkpoint = sft_output(args.model, paired=True)
    required_file = checkpoint if args.model == "gpt" else checkpoint / "adapter_model.safetensors"
    if not required_file.is_file():
        parser.error(f"missing {required_file}. Run sft/train-babi.py --model {args.model} first.")

    model, encoding, context_length = load_inference_model(args.model, checkpoint)
    prompt = format_prompt({"instruction": args.question, "input": args.input})
    ids = encode_prompt({"prompt": prompt}, encoding)
    if len(ids) > context_length:
        parser.error(f"formatted prompt exceeds model context ({context_length} tokens)")
    inputs = torch.tensor([ids], dtype=torch.long)
    print(generate_answer(model, encoding, inputs, args.new_tokens, temperature=1.0, top_k=1))


if __name__ == "__main__":
    main()
