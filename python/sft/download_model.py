import argparse
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError


PYTHON_DIR = Path(__file__).resolve().parents[1]
BASE_MODELS = {
    "llama": ("meta-llama/Llama-3.2-1B", PYTHON_DIR / "llama-3.2-1b"),
    "tinyllama": ("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", PYTHON_DIR / "tinyllama-1.1b"),
}


def main():
    parser = argparse.ArgumentParser(description="Download a pretrained base model.")
    parser.add_argument("--model", choices=BASE_MODELS, default="tinyllama")
    model_id, model_dir = BASE_MODELS[parser.parse_args().model]
    try:
        path = snapshot_download(
            model_id,
            local_dir=model_dir,
            allow_patterns=["*.json", "*.safetensors", "tokenizer.model", "LICENSE*", "USE_POLICY*"],
        )
    except GatedRepoError:
        raise SystemExit(
            f"Access to {model_id} is required. Request access at "
            f"https://huggingface.co/{model_id}, then sign in with the approved "
            "account using `hf auth login` and retry. "
            "If you use a fine-grained token, grant it read access to eligible gated repositories."
        ) from None
    print(f"Saved Llama base model to {path}")


if __name__ == "__main__":
    main()
