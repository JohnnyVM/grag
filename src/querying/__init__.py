from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class QueryRequest:
    query: str
    top_k: int = 5
    filters: dict[str, Any] | None = None


@dataclass(frozen=True)
class RetrievedNode:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    rank: int = 0
    distance: float | None = None


@dataclass(frozen=True)
class QueryResult:
    query: str
    nodes: list[RetrievedNode]


class NodePostprocessor(ABC):
    @abstractmethod
    def process(self, request: QueryRequest, nodes: list[RetrievedNode]) -> list[RetrievedNode]:
        pass


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, request: QueryRequest | str) -> QueryResult:
        pass


class Router(ABC):
    @abstractmethod
    def select(self, request: QueryRequest) -> list[Retriever]:
        pass
