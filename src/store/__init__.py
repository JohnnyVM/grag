from __future__ import annotations

from abc import ABC, abstractmethod

from src.document.v1 import Document
from src.embedding import Embedding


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
