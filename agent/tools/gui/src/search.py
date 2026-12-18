"""
Open a search in Chrome or Safari and right-click to save its HTML on macOS.

Usage:
    python tools/gui/src/search.py google 'apple annual report'
    python tools/gui/src/search.py baidu '年度报告' --browser safari -o baidu.html
"""

import argparse
from pathlib import Path
import re
from subprocess import CalledProcessError
import sys

# Support direct script execution as well as python -m.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.gui.src.impl.browser import BROWSERS, open_search_page
from tools.gui.src.impl.fs import confirm_html_save, validate_output, wait_for_file
from tools.web.src.search import SEARCH_PAGES, build_search_url


SAVED_PAGES_DIR = Path("docs/html")


def saved_page_name(engine: str, query: str) -> str:
    name = re.sub(r"[^\w-]+", "-", query.lower()).strip("-_")
    name = name.encode("utf-8")[:150].decode("utf-8", errors="ignore").rstrip("-_")
    return f"{engine}-{name or 'search'}.html"


def save_page(url: str, browser: str, output: Path) -> Path:
    validate_output(output)
    app = BROWSERS[browser]
    open_search_page(url, app)
    confirm_html_save(app, output)
    return wait_for_file(output)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("engine", choices=tuple(SEARCH_PAGES))
    parser.add_argument("query")
    parser.add_argument("--browser", choices=tuple(BROWSERS), default="chrome")
    parser.add_argument("-o", "--output", type=Path, help="Override the default saved_pages filename")
    args = parser.parse_args()

    try:
        url = build_search_url(args.engine, args.query)
        destination = args.output
        if destination is None:
            SAVED_PAGES_DIR.mkdir(exist_ok=True)
            destination = SAVED_PAGES_DIR / saved_page_name(args.engine, args.query)
        output = save_page(url, args.browser, destination.absolute())
    except (OSError, ValueError, CalledProcessError) as error:
        parser.exit(1, f"search: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
