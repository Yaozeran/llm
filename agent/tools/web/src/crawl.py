"""
Fetch raw HTML from a single page.

Usage:
    python tools/web/src/crawl.py 'https://example.com'
"""

import argparse
import sys
from urllib.parse import urlsplit

import requests


MAX_PAGE_BYTES = 5 * 1024 * 1024
TIMEOUT_SECONDS = 15


def fetch_page(url: str) -> bytes:
    location = urlsplit(url)
    if location.scheme not in {"http", "https"} or not location.hostname:
        raise ValueError("Expected an HTTP or HTTPS URL")

    with requests.get(
        url,
        headers={"User-Agent": "HTML-Crawler/0.1"},
        timeout=TIMEOUT_SECONDS,
        stream=True,
    ) as response:
        response.raise_for_status()
        content = bytearray()
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if len(content) + len(chunk) > MAX_PAGE_BYTES:
                raise ValueError(f"{url}: page exceeds 5 MiB")
            content.extend(chunk)

    return bytes(content)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("url")
    args = parser.parse_args()

    try:
        html = fetch_page(args.url)
    except (requests.RequestException, ValueError) as error:
        parser.exit(1, f"crawl: {error}\n")
    sys.stdout.buffer.write(html)


if __name__ == "__main__":
    main()
