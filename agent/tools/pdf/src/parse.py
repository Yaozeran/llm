"""
Convert a local PDF to Markdown using Docling.

Usage:
    python tools/pdf/parse.py report.pdf
    python tools/pdf/parse.py report.pdf --output summary.md
"""

import argparse
from pathlib import Path


def pdf_to_markdown(source: Path) -> str:
    """
    Return Docling's Markdown export of a local PDF.
    """
    if source.suffix.lower() != ".pdf":
        raise ValueError("Input must have a .pdf extension")
    if not source.is_file():
        raise FileNotFoundError(f"PDF file not found: {source}")

    try:
        from docling.document_converter import DocumentConverter
        from docling.exceptions import ConversionError
    except ModuleNotFoundError as error:
        if error.name != "docling":
            raise
        raise ValueError("Install Docling with python -m pip install -e '.[pdf]'") from error

    try:
        return DocumentConverter().convert(source).document.export_to_markdown()
    except ConversionError as error:
        raise ValueError(f"Docling could not convert {source}: {error}") from error


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, help="Local PDF file")
    parser.add_argument("-o", "--output", type=Path, help="Markdown path (default: same stem as the PDF)")
    args = parser.parse_args()
    output = args.output if args.output is not None else args.source.with_suffix(".md")

    try:
        if output.suffix.lower() != ".md":
            raise ValueError("Output must have a .md extension")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        markdown = pdf_to_markdown(args.source)
        with output.open("x", encoding="utf-8") as file:
            file.write(markdown)
    except (OSError, ValueError) as error:
        parser.exit(1, f"parse: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
