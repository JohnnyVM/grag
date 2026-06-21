from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.document.v1 import Document
from src.embedding import Embedding


@dataclass(frozen=True)
class StoredDocumentMatch:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    rank: int = 0
    distance: float | None = None


class Store(ABC):
    @abstractmethod
    def add(self, documents: list[Document]):
        pass

    @abstractmethod
    def update(self, documents: list[Document]):
        pass

    @abstractmethod
    def upsert(self, documents: list[Document]):
        pass

    @abstractmethod
    def delete(self, documents: list[Document]):
        pass

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[StoredDocumentMatch]:
        pass


class Engine(ABC):
    @abstractmethod
    def __init__(self, embedding: Embedding):
        self.embedding = embedding

    @abstractmethod
    def create(self, name: str) -> Store:
        """Equivalent to create_collection """
        pass

    @abstractmethod
    def get(self, name: str) -> Store:
        """Equivalent to get_collection """
        pass
