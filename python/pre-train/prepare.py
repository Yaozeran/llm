import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import tiktoken

from download_data import DATA_DIR, SHAKESPEARE_DIR, TINYSTORIES_FILES, WIKITEXT_DIR


DATASET_DIRS = {
    "shakespeare": SHAKESPEARE_DIR,
    "tinystories": DATA_DIR / "tinystories",
    "wikitext-2-raw": WIKITEXT_DIR,
}


def tinystories_tokens(path, encoding):
    with path.open(encoding="utf-8") as source:
        story = []
        for line in source:
            if line.strip() == "<|endoftext|>":
                yield encoding.encode_ordinary("".join(story)) + [encoding.eot_token]
                story.clear()
            else:
                story.append(line)
        if story:
            yield encoding.encode_ordinary("".join(story))


def wikitext_tokens(path, encoding):
    from pyarrow.parquet import ParquetFile

    with ParquetFile(path) as source:
        for batch in source.iter_batches(columns=["text"]):
            text = "".join(line or "\n" for line in batch.column(0).to_pylist())
            yield encoding.encode_ordinary(text)


def write_tokens(path, chunks):
    total = 0
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as output:
        partial = Path(output.name)
        try:
            for ids in chunks:
                np.asarray(ids, dtype=np.uint16).tofile(output)
                total += len(ids)
            if total < 2:
                raise ValueError(f"{path} needs at least two tokens.")
            output.close()
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    print(f"{path}: {total:,} tokens", flush=True)


def tokens_ready(path):
    if not path.is_file():
        return False
    size = path.stat().st_size
    return size >= 4 and size % np.dtype(np.uint16).itemsize == 0


def prepare_dataset(dataset: str, data_dir: Path) -> None:
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    if tokens_ready(train_path) and tokens_ready(val_path):
        print(f"{dataset} is already prepared in {data_dir}", flush=True)
        return

    if dataset == "shakespeare":
        names = ("input.txt",)
    elif dataset == "tinystories":
        names = TINYSTORIES_FILES
    else:
        names = ("train.parquet", "validation.parquet")
    sources = [data_dir / name for name in names]
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run download_data.py --dataset {dataset} first.")

    encoding = tiktoken.get_encoding("gpt2")
    if dataset == "shakespeare":
        text = sources[0].read_text(encoding="utf-8")
        split = len(text) * 9 // 10
        train_chunks = [encoding.encode_ordinary(text[:split])]
        val_chunks = [encoding.encode_ordinary(text[split:])]
    else:
        tokenize = tinystories_tokens if dataset == "tinystories" else wikitext_tokens
        train_chunks = tokenize(sources[0], encoding)
        val_chunks = tokenize(sources[1], encoding)
    write_tokens(train_path, train_chunks)
    write_tokens(val_path, val_chunks)


def main():
    parser = argparse.ArgumentParser(description="Tokenize a local pretraining dataset.")
    parser.add_argument("--dataset", choices=DATASET_DIRS, default="shakespeare")
    dataset = parser.parse_args().dataset
    try:
        prepare_dataset(dataset, DATASET_DIRS[dataset])
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
