from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

import pytest

from src.document.v1 import Document
from src.embedding import Embedding
from src.querying import QueryRequest
from src.querying.naive import NaiveRetriever
from src.store.chroma.v1 import ChromaEngine


FIXTURES = Path(__file__).parents[1] / "fixtures" / "querying"

STOPWORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "as",
    "at",
    "best",
    "by",
    "for",
    "from",
    "has",
    "how",
    "in",
    "into",
    "is",
    "it",
    "made",
    "mentions",
    "of",
    "on",
    "or",
    "the",
    "through",
    "to",
    "use",
    "used",
    "what",
    "where",
    "which",
    "with",
}


class TokenOverlapEmbedding(Embedding):
    def __init__(self, corpus: list[str]):
        tokens = sorted({token for text in corpus for token in _tokens(text)})
        self.vocabulary = {token: index for index, token in enumerate(tokens)}

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(query)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * len(self.vocabulary)
        for token in _tokens(text):
            if token in self.vocabulary:
                vector[self.vocabulary[token]] += 1.0
        return vector


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in STOPWORDS
    ]


def _load_json(name: str) -> list[dict]:
    return json.loads((FIXTURES / name).read_text())


def _build_naive_retriever(tmp_path: Path) -> NaiveRetriever:
    document_fixtures = _load_json("documents.json")
    embedding = TokenOverlapEmbedding([fixture["text"] for fixture in document_fixtures])
    engine = ChromaEngine(embedding=embedding, path=str(tmp_path / "chroma"))
    store = engine.create("evaluation_documents")
    documents = []

    for fixture in document_fixtures:
        document = Document().from_markdown(fixture["text"], fixture["name"])
        document.source = fixture["source"]
        document.sha256 = fixture["id"]
        document.category = fixture["category"]
        documents.append(document)

    store.add(documents)
    return NaiveRetriever(store)


def _id_precision(retrieved_ids: list[str], reference_ids: list[str]) -> float:
    if not retrieved_ids:
        return 0.0
    return len(set(retrieved_ids) & set(reference_ids)) / len(retrieved_ids)


def _id_recall(retrieved_ids: list[str], reference_ids: list[str]) -> float:
    if not reference_ids:
        return 0.0
    return len(set(retrieved_ids) & set(reference_ids)) / len(reference_ids)


def _precision_at_k(retrieved_ids: list[str], reference_ids: list[str], k: int) -> float:
    if k < 1:
        return 0.0
    return _id_precision(retrieved_ids[:k], reference_ids)


def _first_match_rank(retrieved_ids: list[str], reference_ids: list[str]) -> int | None:
    return next(
        (index for index, id_ in enumerate(retrieved_ids, start=1) if id_ in reference_ids),
        None,
    )


def _average_precision(retrieved_ids: list[str], reference_ids: list[str]) -> float:
    if not reference_ids:
        return 0.0

    reference_set = set(reference_ids)
    hits = 0
    precision_sum = 0.0

    for rank, id_ in enumerate(retrieved_ids, start=1):
        if id_ not in reference_set:
            continue
        hits += 1
        precision_sum += hits / rank

    return precision_sum / len(reference_set)


def _evaluate_query_case(retriever: NaiveRetriever, case: dict) -> dict:
    started = time.perf_counter()
    result = retriever.retrieve(
        QueryRequest(
            case["query"],
            top_k=case.get("top_k", 3),
            filters=case.get("filters"),
        )
    )
    latency_ms = (time.perf_counter() - started) * 1000
    retrieved_ids = [node.metadata["sha256"] for node in result.nodes]
    reference_ids = case["reference_context_ids"]
    reference_category = case["reference_category"]
    first_match_rank = _first_match_rank(retrieved_ids, reference_ids)

    return {
        "query": case["query"],
        "retrieved_ids": retrieved_ids,
        "precision": _id_precision(retrieved_ids, reference_ids),
        "precision_at_1": _precision_at_k(retrieved_ids, reference_ids, 1),
        "recall": _id_recall(retrieved_ids, reference_ids),
        "hit": 1.0 if first_match_rank else 0.0,
        "mrr": 1.0 / first_match_rank if first_match_rank else 0.0,
        "average_precision": _average_precision(retrieved_ids, reference_ids),
        "top_1_metadata_accuracy": (
            1.0
            if result.nodes
            and result.nodes[0].metadata.get("category") == reference_category
            else 0.0
        ),
        "any_metadata_accuracy": (
            1.0
            if any(node.metadata.get("category") == reference_category for node in result.nodes)
            else 0.0
        ),
        "result_count": len(result.nodes),
        "expected_result_count": case["expected_result_count"],
        "latency_ms": latency_ms,
    }


@pytest.mark.evaluation
def test_naive_retriever_evaluation_report(tmp_path: Path) -> None:
    implementations = {"naive": _build_naive_retriever(tmp_path)}
    cases = _load_json("queries.json")
    rows = []

    for name, retriever in implementations.items():
        for case in cases:
            rows.append({"implementation": name, **_evaluate_query_case(retriever, case)})

    report = {
        name: {
            "precision": statistics.mean(
                row["precision"] for row in rows if row["implementation"] == name
            ),
            "recall": statistics.mean(
                row["recall"] for row in rows if row["implementation"] == name
            ),
            "precision_at_1": statistics.mean(
                row["precision_at_1"] for row in rows if row["implementation"] == name
            ),
            "hit_rate": statistics.mean(
                row["hit"] for row in rows if row["implementation"] == name
            ),
            "mrr": statistics.mean(
                row["mrr"] for row in rows if row["implementation"] == name
            ),
            "mean_average_precision": statistics.mean(
                row["average_precision"] for row in rows if row["implementation"] == name
            ),
            "top_1_metadata_accuracy": statistics.mean(
                row["top_1_metadata_accuracy"]
                for row in rows
                if row["implementation"] == name
            ),
            "any_metadata_accuracy": statistics.mean(
                row["any_metadata_accuracy"]
                for row in rows
                if row["implementation"] == name
            ),
            "avg_latency_ms": statistics.mean(
                row["latency_ms"] for row in rows if row["implementation"] == name
            ),
        }
        for name in implementations
    }

    print(json.dumps(report, indent=2, sort_keys=True))
    assert rows
    for row in rows:
        case = next(case for case in cases if case["query"] == row["query"])
        assert row["retrieved_ids"][0] in case["reference_context_ids"]
        assert row["precision_at_1"] == 1.0
        assert row["recall"] == 1.0
        assert row["hit"] == 1.0
        assert row["mrr"] == 1.0
        assert row["top_1_metadata_accuracy"] == 1.0
        assert row["any_metadata_accuracy"] == 1.0
        assert row["result_count"] == row["expected_result_count"]
        assert row["latency_ms"] >= 0.0

    for metrics in report.values():
        assert 0.0 <= metrics["precision"] <= 1.0
        assert 0.0 <= metrics["recall"] <= 1.0
        assert metrics["precision_at_1"] == 1.0
        assert 0.0 <= metrics["hit_rate"] <= 1.0
        assert metrics["mrr"] == 1.0
        assert metrics["mean_average_precision"] == 1.0
        assert metrics["top_1_metadata_accuracy"] == 1.0
        assert metrics["any_metadata_accuracy"] == 1.0
        assert metrics["avg_latency_ms"] >= 0.0


def test_evaluation_metrics_handle_empty_and_partial_results() -> None:
    reference_ids = ["python-doc", "mars-doc"]

    assert _id_precision([], reference_ids) == 0.0
    assert _id_recall(["python-doc"], []) == 0.0
    assert _precision_at_k(["python-doc", "sourdough-doc"], reference_ids, 1) == 1.0
    assert _precision_at_k(["python-doc", "sourdough-doc"], reference_ids, 0) == 0.0
    assert _first_match_rank(["sourdough-doc", "mars-doc"], reference_ids) == 2
    assert _first_match_rank(["sourdough-doc"], reference_ids) is None
    assert _average_precision(
        ["python-doc", "sourdough-doc", "mars-doc"], reference_ids
    ) == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
