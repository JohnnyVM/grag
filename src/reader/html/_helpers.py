from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen


def is_url(source: str) -> bool:
    return urlparse(source).scheme in {"http", "https"}


def source_name(source: str | Path) -> str:
    if isinstance(source, Path):
        return source.name

    parsed = urlparse(source)
    name = Path(parsed.path).name
    return name or parsed.netloc or source


def read_bytes(source: str | Path) -> bytes:
    if isinstance(source, Path) or not is_url(str(source)):
        return Path(source).read_bytes()

    request = Request(str(source), headers={"User-Agent": "grag/0.1"})
    with urlopen(request, timeout=30) as response:
        return response.read()


def read_text(source: str | Path) -> str:
    return read_bytes(source).decode("utf-8", errors="replace")


def fetch_json(url: str) -> dict:
    raw = read_bytes(url)
    return json.loads(raw.decode("utf-8", errors="replace"))


def html_to_markdown(html: str) -> str:
    parser = _MarkdownHTMLParser()
    parser.feed(html)
    parser.close()
    return parser.markdown


class _MarkdownHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0
        self._pre_depth = 0
        self._link_hrefs: list[str] = []

    @property
    def markdown(self) -> str:
        text = "".join(self._parts)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_map = {key: value for key, value in attrs}

        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1
            return

        if self._skip_depth:
            return

        if tag in {
            "p",
            "div",
            "section",
            "article",
            "header",
            "footer",
            "main",
            "nav",
            "aside",
        }:
            self._parts.append("\n\n")
        elif tag == "br":
            self._parts.append("\n")
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            level = int(tag[1])
            self._parts.append("\n\n" + ("#" * level) + " ")
        elif tag in {"strong", "b"}:
            self._parts.append("**")
        elif tag in {"em", "i"}:
            self._parts.append("*")
        elif tag == "code" and not self._pre_depth:
            self._parts.append("`")
        elif tag == "pre":
            self._parts.append("\n\n```\n")
            self._pre_depth += 1
        elif tag == "a":
            self._parts.append("[")
            self._link_hrefs.append(attrs_map.get("href") or "")
        elif tag == "li":
            self._parts.append("\n- ")
        elif tag == "blockquote":
            self._parts.append("\n\n> ")
        elif tag == "img":
            alt = attrs_map.get("alt") or ""
            src = attrs_map.get("src") or ""
            self._parts.append(f"![{alt}]({src})")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip_depth = max(0, self._skip_depth - 1)
            return

        if self._skip_depth:
            return

        if tag in {
            "p",
            "div",
            "section",
            "article",
            "header",
            "footer",
            "main",
            "nav",
            "aside",
            "li",
            "blockquote",
        }:
            self._parts.append("\n\n")
        elif tag in {"strong", "b"}:
            self._parts.append("**")
        elif tag in {"em", "i"}:
            self._parts.append("*")
        elif tag == "code" and not self._pre_depth:
            self._parts.append("`")
        elif tag == "pre":
            self._pre_depth = max(0, self._pre_depth - 1)
            self._parts.append("\n```\n\n")
        elif tag == "a":
            href = self._link_hrefs.pop() if self._link_hrefs else ""
            self._parts.append(f"]({href})")
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._parts.append("\n\n")
        elif tag in {"ul", "ol"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return

        if self._pre_depth:
            self._parts.append(data)
            return

        if data.strip():
            self._parts.append(re.sub(r"\s+", " ", data))
