from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.document.v1 import Document
from src.embedding import Embedding
from src.querying import QueryRequest
from src.querying.naive import NaiveRetriever
from src.reader.html.v1 import HTML
from src.store.chroma.v1 import ChromaEngine


REAL_TEST_ENV = "REAL_TESTS"


class ExampleEmbedding(Embedding):
    keywords = ("example", "domain")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(query)

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        return [1.0 if keyword in lowered else 0.0 for keyword in self.keywords]


@pytest.mark.real
@pytest.mark.skipif(
    not os.getenv(REAL_TEST_ENV), reason=f"set {REAL_TEST_ENV} to run live querying tests"
)
def test_naive_retriever_queries_real_html_source(tmp_path: Path) -> None:
    markdown = HTML("https://example.com").load_data().getvalue()
    document = Document().from_markdown(markdown, "example.com")
    document.source = "https://example.com"
    document.sha256 = "example-domain"
    document.category = "real-html"

    engine = ChromaEngine(embedding=ExampleEmbedding(), path=str(tmp_path / "chroma"))
    store = engine.create("real_documents")
    store.add([document])

    result = NaiveRetriever(store).retrieve(QueryRequest("Example Domain", top_k=1))

    assert len(result.nodes) == 1
    assert result.nodes[0].metadata["source"] == "https://example.com"
    assert result.nodes[0].metadata["category"] == "real-html"
    assert "Example Domain" in result.nodes[0].text
