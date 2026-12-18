import argparse
from dataclasses import asdict

import tiktoken
import torch
from torch.nn.utils.rnn import pad_sequence

from prepare import format_prompt
from train import GPT, config, encode_example


QA_PAIRS = (
    (
        "What is the capital of France?",
        "Paris is the capital of France. The Seine runs through the city, which is home to the Eiffel Tower.",
    ),
    (
        "What is the capital of Germany?",
        "The capital of Germany is Berlin. The city is known for the Brandenburg Gate and the remains of the Berlin Wall.",
    ),
    (
        "What is the capital of Japan?",
        "Tokyo is the capital of Japan. It is on the eastern side of Honshu, the country's largest island.",
    ),
    (
        "What is the capital of China?",
        "Beijing is the capital of China. The Forbidden City, a former imperial palace, stands in the center of Beijing.",
    ),
    (
        "What is the capital of Italy?",
        "Italy's capital is Rome. The city sits on the Tiber River and is home to the Colosseum.",
    ),
)


def main():
    parser = argparse.ArgumentParser(description="Test SFT by fitting five questions on CPU.")
    parser.add_argument("--steps", type=int, default=160)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    checkpoint = config.checkpoint
    if not checkpoint.is_file():
        parser.error(f"missing checkpoint {checkpoint}. Set the path in SFTConfig.")
    output = checkpoint.with_name(f"{checkpoint.stem}-weak-long-sft.pt")
    if output.resolve() == checkpoint.resolve():
        parser.error("output must be separate from the input checkpoint")

    torch.manual_seed(42)
    model = GPT.from_pretrained(checkpoint)
    encoding = tiktoken.get_encoding("gpt2")
    examples = []
    for question, answer in QA_PAIRS:
        prompt = format_prompt({"instruction": question})
        example = encode_example({"prompt": prompt, "answer": answer}, encoding, model.config.block_size)
        if example is None:
            parser.error(f"formatted question and answer exceed checkpoint context: {question}")
        examples.append(example)

    inputs = pad_sequence([x[0] for x, _ in examples], batch_first=True)
    targets = pad_sequence([y[0] for _, y in examples], batch_first=True, padding_value=-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"Step {step}/{args.steps} | answer loss {loss.item():.4f}", flush=True)

    torch.save({"config": asdict(model.config), "model": model.state_dict()}, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
