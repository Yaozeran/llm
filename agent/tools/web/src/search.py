"""
Build a Google or Baidu search URL.

Usage:
    python tools/web/src/search.py google 'apple 2026 annual report'
    python tools/web/src/search.py baidu '苹果2026年度报告'
"""

import argparse
from urllib.parse import urlencode


SEARCH_PAGES = {
    "google": ("https://www.google.com/search", "q"),
    "baidu": ("https://www.baidu.com/s", "wd"),
}


def build_search_url(engine: str, query: str) -> str:
    """Build a search URL with the engine's query parameter."""
    if engine not in SEARCH_PAGES:
        raise ValueError("Engine must be google or baidu")
    query = query.strip()
    if not query:
        raise ValueError("Search query cannot be blank")

    page, parameter = SEARCH_PAGES[engine]
    return f"{page}?{urlencode({parameter: query})}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("engine", choices=tuple(SEARCH_PAGES))
    parser.add_argument("query")
    args = parser.parse_args()
    try:
        url = build_search_url(args.engine, args.query)
    except ValueError as error:
        parser.exit(1, f"search: {error}\n")
    print(url)


if __name__ == "__main__":
    main()
