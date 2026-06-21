from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


class Chunker(ABC):
    """Abstract base class for chunkers."""

    @abstractmethod
    def chunk(self, text: str) -> List[List[str]]:
        """Chunk the text into smaller pieces."""
        raise NotImplementedError
