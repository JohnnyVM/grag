from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re

from src.document import Document
from src.reader import Reader

from src.reader.html import _helpers as html_helpers
from src.reader.html.url.github.v1 import HTML as GitHubHTML


class HTML(Reader):
    def __init__(self, file: str | Path, metadata: dict | None = None) -> None:
        self.file = Path(file)
        self.source = str(file)
        self.extra_metadata = metadata or {}

    def load_data(self) -> Document:
        if re.search(r"github\.com", self.source):
            return GitHubHTML(self.source, self.extra_metadata).load_data()

        raw_bytes, _markdown = self._load_markdown_source()
        document = Document()
        document.name = html_helpers.source_name(self.source)
        document.sha256 = sha256(raw_bytes).hexdigest()
        document.mimetype = "text/markdown"
        document.source = self.source
        document.node = []
        return document

    def _load_markdown_source(self) -> tuple[bytes, str]:
        if html_helpers.is_url(self.source):
            raw_bytes = html_helpers.read_bytes(self.source)
            html = raw_bytes.decode("utf-8", errors="replace")
        else:
            raw_bytes = self.file.read_bytes()
            html = raw_bytes.decode("utf-8", errors="replace")

        return raw_bytes, html_helpers.html_to_markdown(html)
