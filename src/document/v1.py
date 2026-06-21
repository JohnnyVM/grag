import re

from pathlib import Path
from mimetypes import MimeTypes
from uuid import UUID


class Document:
    name: str
    sha256: str
    source: str
    text: list[str]
    mimetype: MimeTypes

    def __init__(self, chunker=None):
        """Initialize Document with optional chunker."""
        self.chunker = chunker
        self.name = ""
        self.sha256 = ""
        self.source = ""
        self.text = []
        self.mimetype = MimeTypes()

    def to_markdown(self) -> str:
        """Convert document to markdown format."""
        # Join the text lines into a single string
        return "\n".join(self.text)

    def from_markdown(
        self, markdown_content: str, name: str = "document.md"
    ) -> "Document":
        """Create a Document from markdown content with chunking."""
        # Store the markdown content as text
        self.name = name
        self.source = name
        self.mimetype = "text/markdown"
        self.text = markdown_content.split("\n")

        # If chunker is available, use it to create chunks
        if self.chunker is not None:
            # Use the chunker to split content into chunks
            chunks = self.chunker.chunk(markdown_content)

            # Store chunks as text
            self.text = []
            for chunk_lines in chunks:
                self.text.extend(chunk_lines)

        return self
