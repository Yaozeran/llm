# Agent tools

Install the project dependencies in a virtual environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Web tools

`crawl.py` fetches one page and writes its HTML bytes to standard output. `selector.py` reads HTML from standard input and prints the matching elements, including their tags and attributes.

```sh
python tools/web/src/crawl.py https://example.com > page.html
python tools/web/src/selector.py 'h1' < page.html
python tools/web/src/crawl.py https://example.com | python tools/web/src/selector.py 'h1'
```

`search.py` prints a search URL using Google’s `q` parameter or Baidu’s `wd` parameter. Query spaces are encoded as `+`, and literal plus signs are encoded as `%2B`.

```sh
python tools/web/src/search.py google 'annual report'
python tools/web/src/search.py baidu '年度报告'
```

Pass the generated URL to `crawl.py`, then pipe the HTML to `selector.py` to print matching links.

```sh
url=$(python tools/web/src/search.py google 'annual report')
python tools/web/src/crawl.py "$url" |
  python tools/web/src/selector.py 'a[href]:has(h3)' --attr href
url=$(python tools/web/src/search.py baidu '年度报告')
python tools/web/src/crawl.py "$url" |
  python tools/web/src/selector.py '#content_left h3 a[href]' --attr href
```

These selectors depend on the markup served by each engine. The output contains the original `href` values, which may be relative paths or redirect links.

## Browser search

`tools/gui/src/search.py` opens the search URL in Chrome or Safari on macOS. Grant Accessibility access to the app running the command and allow it to control System Events if macOS prompts you. When the browser opens, place the cursor over a blank area of the page. The tool right-clicks there, then uses the browser’s Save As shortcut and fills in the HTML format, directory, and filename. By default, pages are saved under `saved_pages/` in the directory where you ran the command, with a name based on the engine and query, such as `saved_pages/google-apple-annual-report.html`. Use `--output` to specify another path.

```sh
python tools/gui/src/search.py google 'annual report'
python tools/gui/src/search.py baidu '年度报告'
python tools/gui/src/search.py baidu '年度报告' --browser safari -o baidu.html
```

## PDF tools

Install the PDF extra to use Docling. The first conversion may download model files.

```sh
python -m pip install -e '.[pdf]'
python tools/pdf/parse.py report.pdf
python tools/pdf/parse.py report.pdf --output report-text.md
```

The parser writes UTF-8 Markdown beside the PDF by default and rejects an existing destination.
