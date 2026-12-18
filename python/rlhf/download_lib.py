import subprocess
from pathlib import Path


REFS_DIR = Path(__file__).resolve().parents[2] / "libs" / "refs"
REPOSITORIES = {
    "trl": "https://github.com/huggingface/trl.git",
    "verl": "https://github.com/verl-project/verl.git",
    "OpenRLHF": "https://github.com/OpenRLHF/OpenRLHF.git",
}


def main() -> None:
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    failures = []
    for name, url in REPOSITORIES.items():
        destination = REFS_DIR / name
        if destination.exists():
            print(f"Skipping existing path {destination}", flush=True)
            continue
        try:
            subprocess.run(["git", "clone", "--depth", "1", url, str(destination)], check=True)
        except subprocess.CalledProcessError:
            failures.append(name)

    if failures:
        raise SystemExit(f"Could not clone: {', '.join(failures)}")


if __name__ == "__main__":
    main()
