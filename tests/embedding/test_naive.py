from __future__ import annotations

import src.embedding.naive as naive_module
from src.chunker.v1 import NaiveChunker
from src.embedding.naive import NaiveEmbedding


class FakeVector:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return self._values


class FakeTextEmbedding:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def embed(self, texts):
        for text in texts:
            yield FakeVector([float(len(text)), 1.0, 2.0])


def test_naive_embedding_embeds_small_text(monkeypatch):
    monkeypatch.setattr(naive_module, "TextEmbedding", FakeTextEmbedding)

    embedding = NaiveEmbedding(NaiveChunker(chunk_size=64))

    vectors = embedding.embed_documents(["small text"])
    query_vector = embedding.embed_query("question")

    assert vectors == [[10.0, 1.0, 2.0]]
    assert query_vector == [8.0, 1.0, 2.0]


def test_naive_embedding_returns_one_vector_per_document(monkeypatch):
    monkeypatch.setattr(naive_module, "TextEmbedding", FakeTextEmbedding)

    embedding = NaiveEmbedding(NaiveChunker(chunk_size=5))

    vectors = embedding.embed_documents(["abcdefghij", ""])

    assert vectors == [[5.0, 1.0, 2.0], [0.0, 1.0, 2.0]]
