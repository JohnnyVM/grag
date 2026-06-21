from __future__ import annotations

from typing import Iterable, List

try:
    from fastembed import TextEmbedding
except ImportError:  # pragma: no cover - exercised when dependency is missing
    TextEmbedding = None
from src.embedding import Embedding
from src.chunker import Chunker


class NaiveEmbedding(Embedding):
    def __init__(self, chunker: Chunker, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.chunker = chunker
        if TextEmbedding is None:
            raise ImportError(
                "fastembed is required for NaiveEmbedding. Install grag with its runtime dependencies."
            )
        self.model = TextEmbedding(model_name=model_name)

    def _flatten_chunks(self, text: str) -> List[str]:
        flattened_chunks: List[str] = []
        for chunk in self.chunker.chunk(text):
            flattened_chunks.extend(chunk)
        return flattened_chunks

    def _embed_texts(self, texts: Iterable[str]) -> List[List[float]]:
        return [list(map(float, vector.tolist())) for vector in self.model.embed(texts)]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed each document into one vector after chunking its text."""
        embeddings: List[List[float]] = []

        for text in texts:
            flattened_chunks = self._flatten_chunks(text)
            if not flattened_chunks:
                flattened_chunks = [text]
            chunk_embeddings = self._embed_texts(flattened_chunks)
            dimensions = len(chunk_embeddings[0])
            embeddings.append(
                [
                    sum(vector[index] for vector in chunk_embeddings)
                    / len(chunk_embeddings)
                    for index in range(dimensions)
                ]
            )

        return embeddings

    def embed_query(self, query: str) -> List[float]:
        """Embed a query by chunking it and returning the first chunk's embedding."""
        flattened_chunks = self._flatten_chunks(query)
        query_text = flattened_chunks[0] if flattened_chunks else query
        return self._embed_texts([query_text])[0]
