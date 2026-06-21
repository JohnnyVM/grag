from __future__ import annotations

import json
from pathlib import Path

from src.document.v1 import Document
from src.embedding import Embedding
from src.querying import NodePostprocessor, QueryRequest, RetrievedNode
from src.querying.naive import NaiveRetriever
from src.store.chroma.v1 import ChromaEngine


FIXTURES = Path(__file__).parents[1] / "fixtures" / "querying"


class KeywordEmbedding(Embedding):
    keywords = ("python", "sourdough", "mars")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(query)

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        vector = [1.0 if keyword in lowered else 0.0 for keyword in self.keywords]
        return vector if any(vector) else [0.0, 0.0, 0.0]


class CategoryPostprocessor(NodePostprocessor):
    def __init__(self, category: str) -> None:
        self.category = category

    def process(self, request: QueryRequest, nodes: list[RetrievedNode]) -> list[RetrievedNode]:
        return [node for node in nodes if node.metadata.get("category") == self.category]


def _load_documents() -> list[dict[str, str]]:
    return json.loads((FIXTURES / "documents.json").read_text())


def _build_store(tmp_path: Path):
    engine = ChromaEngine(embedding=KeywordEmbedding(), path=str(tmp_path / "chroma"))
    store = engine.create("documents")
    documents = []

    for fixture in _load_documents():
        document = Document().from_markdown(fixture["text"], fixture["name"])
        document.source = fixture["source"]
        document.sha256 = fixture["id"]
        document.category = fixture["category"]
        documents.append(document)

    store.add(documents)
    return store


def test_naive_retriever_returns_ranked_nodes_from_fixture_data(tmp_path: Path) -> None:
    retriever = NaiveRetriever(_build_store(tmp_path))

    result = retriever.retrieve(QueryRequest("Which document talks about Python code?", top_k=2))

    assert result.query == "Which document talks about Python code?"
    assert len(result.nodes) == 2
    assert result.nodes[0].metadata["sha256"] == "python-doc"
    assert result.nodes[0].metadata["name"] == "python.md"
    assert result.nodes[0].metadata["category"] == "programming"
    assert result.nodes[0].rank == 1
    assert result.nodes[0].distance is not None
    assert "Python is a programming language" in result.nodes[0].text


def test_naive_retriever_accepts_string_query(tmp_path: Path) -> None:
    retriever = NaiveRetriever(_build_store(tmp_path))

    result = retriever.retrieve("How is sourdough bread made?")

    assert result.nodes[0].metadata["sha256"] == "sourdough-doc"


def test_naive_retriever_passes_metadata_filters_to_store(tmp_path: Path) -> None:
    retriever = NaiveRetriever(_build_store(tmp_path))

    result = retriever.retrieve(
        QueryRequest(
            query="Which document talks about Python code?",
            top_k=3,
            filters={"category": "astronomy"},
        )
    )

    assert {node.metadata["sha256"] for node in result.nodes} == {
        "mars-doc",
        "jupiter-doc",
    }
    assert {node.metadata["category"] for node in result.nodes} == {"astronomy"}


def test_naive_retriever_runs_postprocessors(tmp_path: Path) -> None:
    retriever = NaiveRetriever(
        _build_store(tmp_path),
        postprocessors=[CategoryPostprocessor("cooking")],
    )

    result = retriever.retrieve(QueryRequest("Which document talks about Python code?", top_k=10))

    assert {node.metadata["sha256"] for node in result.nodes} == {
        "sourdough-doc",
        "kimchi-doc",
    }
    assert {node.metadata["category"] for node in result.nodes} == {"cooking"}
