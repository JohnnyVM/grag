from __future__ import annotations

from unittest.mock import Mock

import src.embedding.naive as naive_module
from src.chunker.v1 import NaiveChunker
from src.document.v1 import Document
from src.embedding.naive import NaiveEmbedding
from src.store.chroma.v1 import ChromaEngine


def _embed(texts):
    return iter(
        [Mock(tolist=Mock(return_value=[float(len(text)), 1.0, 2.0])) for text in texts]
    )


def test_chroma_store_methods_with_naive_embedding(monkeypatch, tmp_path):
    text_embedding = Mock()
    text_embedding.embed.side_effect = _embed
    monkeypatch.setattr(naive_module, "TextEmbedding", Mock(return_value=text_embedding))

    embedding = NaiveEmbedding(NaiveChunker(chunk_size=256))
    engine = ChromaEngine(embedding=embedding, path=str(tmp_path / "chroma"))
    store = engine.create("documents")

    created = Document().from_markdown("# Doc first body", "doc.md")
    created.source = "source-1"
    created.sha256 = "source-1"
    store.add([created])

    same_store = engine.get("documents")
    created_result = same_store.collection.get(ids=[store.collection.get()["ids"][0]])
    assert created_result["documents"] == ["# Doc first body"]
    assert created_result["metadatas"][0]["name"] == "doc.md"

    updated = Document().from_markdown("# Doc updated body", "doc.md")
    updated.source = "source-1"
    updated.sha256 = "source-1"
    store.update([updated])

    updated_result = store.collection.get(ids=[store.collection.get()["ids"][0]])
    assert updated_result["documents"] == ["# Doc updated body"]

    upserted = Document().from_markdown("# Other second body", "doc-2.md")
    upserted.source = "source-2"
    upserted.sha256 = "source-2"
    store.upsert([upserted])

    all_documents = store.collection.get()
    assert set(all_documents["documents"]) == {
        "# Doc updated body",
        "# Other second body",
    }

    store.delete([updated])

    remaining = store.collection.get()
    assert remaining["documents"] == ["# Other second body"]


def test_chroma_store_accepts_multi_chunk_document(monkeypatch, tmp_path):
    text_embedding = Mock()
    text_embedding.embed.side_effect = _embed
    monkeypatch.setattr(naive_module, "TextEmbedding", Mock(return_value=text_embedding))

    embedding = NaiveEmbedding(NaiveChunker(chunk_size=5))
    engine = ChromaEngine(embedding=embedding, path=str(tmp_path / "chroma"))
    store = engine.create("multi-chunk-documents")

    document = Document().from_markdown("abcdefghij", "doc.md")
    document.source = "source-1"
    document.sha256 = "source-1"

    store.add([document])

    result = store.collection.get()
    assert result["documents"] == ["abcdefghij"]
