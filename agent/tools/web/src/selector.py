"""
Select HTML elements using a CSS selector. Reads HTML from standard input.

Usage:
    python tools/web/src/selector.py 'main h1' < page.html
    python tools/web/src/crawl.py https://example.com | python tools/web/src/selector.py 'h1'
    python tools/web/src/selector.py 'a[href]' --attr href < page.html
"""

import argparse
import sys

from bs4 import BeautifulSoup, Tag
from soupsieve import SelectorSyntaxError


def select_elements(html: bytes | str, selector: str) -> list[Tag]:
    """Return matching tags in document order."""
    page = BeautifulSoup(html, "html.parser")
    try:
        return page.select(selector)
    except SelectorSyntaxError as error:
        raise ValueError(f"Invalid CSS selector: {selector!r}") from error


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("selector", help="CSS selector to match")
    parser.add_argument("--attr", help="Print this attribute from each match")
    args = parser.parse_args()

    try:
        elements = select_elements(sys.stdin.buffer.read(), args.selector)
    except ValueError as error:
        parser.exit(1, f"selector: {error}\n")
    for element in elements:
        if args.attr is None:
            print(element)
        elif args.attr in element.attrs:
            print(" ".join(element.get_attribute_list(args.attr)))


if __name__ == "__main__":
    main()
