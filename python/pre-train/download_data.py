import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from huggingface_hub import hf_hub_download


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SHAKESPEARE_DIR = DATA_DIR / "shakespeare"
SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
TINYSTORIES_REPO = "roneneldan/TinyStories"
TINYSTORIES_FILES = ("TinyStories-train.txt", "TinyStories-valid.txt")
WIKITEXT_DIR = DATA_DIR / "wikitext-2-raw-v1"
WIKITEXT_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1"
WIKITEXT_SPLITS = ("train", "validation", "test")


def download_file(url: str, destination: Path) -> None:
    if destination.is_file():
        print(f"Already downloaded {destination}", flush=True)
        return

    print(f"Downloading {destination.name}", flush=True)
    with requests.get(url, stream=True, timeout=(10, 60)) as response:
        response.raise_for_status()
        with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as output:
            partial = Path(output.name)
            try:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    output.write(chunk)
                output.close()
                partial.replace(destination)
            finally:
                partial.unlink(missing_ok=True)
    print(f"Saved {destination}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download raw text for pretraining.")
    parser.add_argument(
        "--dataset",
        choices=("shakespeare", "tinystories", "wikitext-2-raw", "all"),
        default="all",
    )
    dataset = parser.parse_args().dataset

    if dataset in ("shakespeare", "all"):
        SHAKESPEARE_DIR.mkdir(parents=True, exist_ok=True)
        download_file(SHAKESPEARE_URL, SHAKESPEARE_DIR / "input.txt")

    if dataset in ("tinystories", "all"):
        stories_dir = DATA_DIR / "tinystories"
        for filename in TINYSTORIES_FILES:
            path = hf_hub_download(
                repo_id=TINYSTORIES_REPO,
                repo_type="dataset",
                filename=filename,
                local_dir=stories_dir,
            )
            print(f"Ready: {path}", flush=True)

    if dataset in ("wikitext-2-raw", "all"):
        WIKITEXT_DIR.mkdir(parents=True, exist_ok=True)
        for split in WIKITEXT_SPLITS:
            download_file(
                f"{WIKITEXT_URL}/{split}-00000-of-00001.parquet",
                WIKITEXT_DIR / f"{split}.parquet",
            )


if __name__ == "__main__":
    main()
