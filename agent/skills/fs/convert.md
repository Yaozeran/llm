# File conversion

Run commands from the repository root. Activate `.venv` or use `.venv/bin/python` in place of `python`.

| Requested operation | Command |
| --- | --- |
| Convert XLS to XLSX | `python tools/excel/src/compat.py input.xls` |
| Convert XLSX to XLS | `python tools/excel/src/compat.py input.xlsx` |
| Convert PDF to Markdown | `python tools/pdf/parse.py input.pdf` |

Quote paths containing spaces. Both tools accept `--output PATH`. Without it, the output goes beside the input with the new extension. Both CLIs reject an existing output file. Verify the resulting file and report its path.

## Excel

The converter copies cell values. For formulas, it uses the cached results available in the input workbook. Use this tool for format conversion when the task calls for cell values. The repository's Excel `read.py` and `write.py` files are placeholders without CLI entry points.

## PDF

The parser uses Docling. If Docling is missing, install it with `python -m pip install -e '.[pdf]'`. The first conversion may download model files. If model initialization or conversion fails, report the error and leave the output unclaimed.
