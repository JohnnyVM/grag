from __future__ import annotations

from hashlib import sha256
from mimetypes import MimeTypes
from pathlib import Path

from pypdf import PdfReader

from src.document import Document
from src.reader import Reader


class PDF(Reader):
    def __init__(self, file: str | Path, metadata: dict | None = None) -> None:
        self.file = Path(file)
        self.extra_metadata = metadata or {}

    def load_data(self) -> Document:
        raw_bytes = self.file.read_bytes()
        markdown = self._to_markdown()

        document = Document()
        document.name = self.file.name
        document.sha256 = sha256(raw_bytes).hexdigest()
        document.mimetype = MimeTypes().guess_type(str(self.file))[0]
        document.source = str(self.file)
        document.node = []
        return document

    def _to_markdown(self) -> str:
        reader = PdfReader(str(self.file))
        pages: list[str] = []

        for index, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            pages.append(f"## Page {index}\n\n{text}")

        return "\n\n".join(pages).strip()
