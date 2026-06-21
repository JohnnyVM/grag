from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


class Embedding(ABC):
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        pass
