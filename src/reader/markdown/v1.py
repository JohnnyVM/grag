from __future__ import annotations

from hashlib import sha256
from mimetypes import MimeTypes
from pathlib import Path
from io import StringIO

from src.document.v1 import Document
from src.reader import Reader


class Markdown(Reader):
    def __init__(self, file: str | Path, metadata: dict | None = None) -> None:
        self.file = Path(file)
        self.extra_metadata = metadata or {}

    def load_data(self) -> StringIO:
        raw_bytes = self.file.read_bytes()
        markdown = self._to_markdown()

        # Create StringIO from the markdown content
        return StringIO(markdown)

    def _to_markdown(self) -> str:
        return self.file.read_text(encoding="utf-8")
