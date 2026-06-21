from __future__ import annotations

from abc import ABC, abstractmethod


class Embedding(ABC):
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.model.encode(t).tolist() for t in texts]
            
    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        return self.model.encode([query]).tolist()
