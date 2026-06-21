from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
import types
from pathlib import Path

import pytest

from src.document.v1 import Document
from src.embedding import Embedding
from src.querying import QueryRequest
from src.querying.naive import NaiveRetriever
from src.store.chroma.v1 import ChromaEngine

# RAGAS 0.4 imports this optional LLM integration even for ID-only metrics.
vertexai = types.ModuleType("langchain_community.chat_models.vertexai")
vertexai.ChatVertexAI = object
sys.modules.setdefault("langchain_community.chat_models.vertexai", vertexai)

pytest.importorskip("ragas")
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall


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


def _load_json(name: str) -> list[dict]:
    return json.loads((FIXTURES / name).read_text())


def _build_naive_retriever(tmp_path: Path) -> NaiveRetriever:
    engine = ChromaEngine(embedding=KeywordEmbedding(), path=str(tmp_path / "chroma"))
    store = engine.create("evaluation_documents")
    documents = []

    for fixture in _load_json("documents.json"):
        document = Document().from_markdown(fixture["text"], fixture["name"])
        document.source = fixture["source"]
        document.sha256 = fixture["id"]
        document.category = fixture["category"]
        documents.append(document)

    store.add(documents)
    return NaiveRetriever(store)


async def _score_ids(metric, retrieved_ids: list[str], reference_ids: list[str]) -> float:
    sample = SingleTurnSample(
        retrieved_context_ids=retrieved_ids,
        reference_context_ids=reference_ids,
    )
    return float(await metric.single_turn_ascore(sample))


@pytest.mark.evaluation
def test_naive_retriever_evaluation_report(tmp_path: Path) -> None:
    implementations = {"naive": _build_naive_retriever(tmp_path)}
    precision_metric = IDBasedContextPrecision()
    recall_metric = IDBasedContextRecall()
    rows = []

    for name, retriever in implementations.items():
        for case in _load_json("queries.json"):
            started = time.perf_counter()
            result = retriever.retrieve(QueryRequest(case["query"], top_k=3))
            latency_ms = (time.perf_counter() - started) * 1000
            retrieved_ids = [node.metadata["sha256"] for node in result.nodes]
            reference_ids = case["reference_context_ids"]
            reference_category = case["reference_category"]

            precision = asyncio.run(
                _score_ids(precision_metric, retrieved_ids, reference_ids)
            )
            recall = asyncio.run(_score_ids(recall_metric, retrieved_ids, reference_ids))
            first_match_index = next(
                (index for index, id_ in enumerate(retrieved_ids, start=1) if id_ in reference_ids),
                None,
            )
            rows.append(
                {
                    "implementation": name,
                    "query": case["query"],
                    "precision": precision,
                    "recall": recall,
                    "hit": 1.0 if first_match_index else 0.0,
                    "mrr": 1.0 / first_match_index if first_match_index else 0.0,
                    "top_1_metadata_accuracy": (
                        1.0
                        if result.nodes
                        and result.nodes[0].metadata.get("category") == reference_category
                        else 0.0
                    ),
                    "any_metadata_accuracy": (
                        1.0
                        if any(
                            node.metadata.get("category") == reference_category
                            for node in result.nodes
                        )
                        else 0.0
                    ),
                    "latency_ms": latency_ms,
                }
            )

    report = {
        name: {
            "precision": statistics.mean(
                row["precision"] for row in rows if row["implementation"] == name
            ),
            "recall": statistics.mean(
                row["recall"] for row in rows if row["implementation"] == name
            ),
            "hit_rate": statistics.mean(
                row["hit"] for row in rows if row["implementation"] == name
            ),
            "mrr": statistics.mean(
                row["mrr"] for row in rows if row["implementation"] == name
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
    for metrics in report.values():
        assert 0.0 <= metrics["precision"] <= 1.0
        assert 0.0 <= metrics["recall"] <= 1.0
        assert 0.0 <= metrics["hit_rate"] <= 1.0
        assert metrics["avg_latency_ms"] >= 0.0
