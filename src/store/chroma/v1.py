from __future__ import annotations

from hashlib import sha256
from typing import Any

try:
    import chromadb
    from chromadb.api.models.Collection import Collection
    from chromadb.api.types import EmbeddingFunction
except ImportError:  # pragma: no cover - exercised when dependency is missing
    chromadb = None
    Collection = Any
    EmbeddingFunction = Any

from src.document.v1 import Document
from src.embedding import Embedding
from src.store import Engine, Store, StoredDocumentMatch


class ChromaEmbeddingFunction(EmbeddingFunction[str]):
    def __init__(self, embedding: Embedding | None):
        self.embedding = embedding

    @staticmethod
    def name() -> str:
        return "ChromaEmbeddingFunction"

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "ChromaEmbeddingFunction":
        return ChromaEmbeddingFunction(None)

    def get_config(self) -> dict[str, str]:
        embedding_class = (
            self.embedding.__class__.__name__ if self.embedding is not None else "unbound"
        )
        return {"embedding_class": embedding_class}

    def __call__(self, input: list[str]) -> list[list[float]]:
        if self.embedding is None:
            raise ValueError("ChromaEmbeddingFunction requires a live embedding instance.")
        vectors = self.embedding.embed_documents(input)
        if len(vectors) != len(input):
            raise ValueError(
                "Embedding must return one vector per document for Chroma storage."
            )
        return vectors


class ChromaStore(Store):
    def __init__(self, collection: Collection):
        self.collection = collection

    def add(self, documents: list[Document]):
        payload = _documents_to_payload(documents)
        if not payload["ids"]:
            return
        self.collection.add(**payload)

    def update(self, documents: list[Document]):
        payload = _documents_to_payload(documents)
        if not payload["ids"]:
            return
        self.collection.update(**payload)

    def upsert(self, documents: list[Document]):
        payload = _documents_to_payload(documents)
        if not payload["ids"]:
            return
        self.collection.upsert(**payload)

    def delete(self, documents: list[Document]):
        ids = [_document_id(document) for document in documents]
        if not ids:
            return
        self.collection.delete(ids=ids)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[StoredDocumentMatch]:
        if top_k < 1:
            return []

        result = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where=filters,
            include=["documents", "metadatas", "distances"],
        )
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        matches: list[StoredDocumentMatch] = []
        for rank, id_ in enumerate(ids, start=1):
            distance = distances[rank - 1] if rank - 1 < len(distances) else None
            matches.append(
                StoredDocumentMatch(
                    id=id_,
                    text=documents[rank - 1] if rank - 1 < len(documents) else "",
                    metadata=metadatas[rank - 1] if rank - 1 < len(metadatas) else {},
                    rank=rank,
                    distance=float(distance) if distance is not None else None,
                )
            )
        return matches


class ChromaEngine(Engine):
    def __init__(self, embedding: Embedding, path: str = ".chroma"):
        super().__init__(embedding)
        if chromadb is None:
            raise ImportError(
                "chromadb is required for the Chroma store engine. Install grag with its runtime dependencies."
            )
        self._embedding_function = ChromaEmbeddingFunction(embedding)
        self.client = chromadb.PersistentClient(path=path)

    def create(self, name: str) -> Store:
        collection = self.client.create_collection(
            name=name,
            embedding_function=self._embedding_function,
        )
        return ChromaStore(collection)

    def get(self, name: str) -> Store:
        collection = self.client.get_collection(
            name=name,
            embedding_function=self._embedding_function,
        )
        return ChromaStore(collection)


def _document_id(document: Document) -> str:
    raw_identifier = document.sha256 or document.source or document.name or _document_text(document)
    return sha256(raw_identifier.encode("utf-8")).hexdigest()


def _document_text(document: Document) -> str:
    return "\n".join(document.text)


def _document_metadata(document: Document) -> dict[str, Any]:
    metadata = {
        "name": document.name,
        "sha256": document.sha256,
        "source": document.source,
        "mimetype": str(document.mimetype),
    }
    if hasattr(document, "category"):
        metadata["category"] = document.category
    return metadata


def _documents_to_payload(documents: list[Document]) -> dict[str, list[Any]]:
    return {
        "ids": [_document_id(document) for document in documents],
        "documents": [_document_text(document) for document in documents],
        "metadatas": [_document_metadata(document) for document in documents],
    }
