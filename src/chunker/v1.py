from __future__ import annotations

from typing import List
from io import StringIO

from src.chunker import Chunker


class NaiveChunker(Chunker):
    """Naive chunker that splits text into chunks of fixed size."""

    def __init__(self, chunk_size: int = 512) -> None:
        self.chunk_size = chunk_size

    def chunk(self, text: str) -> List[List[str]]:
        """Split the text into chunks of fixed size."""
        chunks: List[List[str]] = []

        # Split content into chunks of chunk_size characters
        for i in range(0, len(text), self.chunk_size):
            chunk = text[i : i + self.chunk_size]
            # Split chunk into lines for better handling
            lines = chunk.split("\n")
            chunks.append(lines)

        return chunks
