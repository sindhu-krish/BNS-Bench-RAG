"""Unit tests for dense, BM25, RRF hybrid retrieval and exact-section boosting in src/retrieve.py.

Dense vector search is backed by an in-memory BM25-scored fake Chroma store so
retrieval logic is exercised deterministically without requiring Ollama.

Run:  pytest tests/test_retrieve.py -v
"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src import retrieve
from src.index import bm25_search as raw_bm25
from src.retrieve import (BOOST_SCORE, apply_section_boost, bm25_search, chunks_by_id,
                          dense_search, explicit_sections, fetch_chunks, hybrid_search,
                          missing_explicit_sections, rerank, rrf_fuse)


class FakeChromaStore:
    """Minimal stand-in for Chroma exposing similarity_search_with_score and get."""

    def similarity_search_with_score(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        """Score real chunks via BM25 and convert to cosine-like distance in [0, 1]."""
        model, ids = retrieve.cached_bm25()
        lookup = chunks_by_id()
        hits = raw_bm25(model, ids, query, k=k)
        if not hits:
            # Mimic Chroma always returning k nearest chunks even on unrelated queries.
            return [(lookup[cid], 0.9) for cid in ids[:k]]
        max_score = hits[0][1] or 1.0
        return [(lookup[cid], max(0.05, 1.0 - 0.8 * (score / max_score))) for cid, score in hits]

    def get(self, ids: list[str], include: list[str] | None = None) -> dict:
        """Fetch real chunks by id."""
        lookup = chunks_by_id()
        found = [lookup[cid] for cid in ids if cid in lookup]
        return {
            "ids": [d.metadata["chunk_id"] for d in found],
            "documents": [d.page_content for d in found],
            "metadatas": [d.metadata for d in found],
        }


@pytest.fixture
def fake_store(monkeypatch: pytest.MonkeyPatch) -> FakeChromaStore:
    """Patch cached_vectorstore with FakeChromaStore."""
    store = FakeChromaStore()
    monkeypatch.setattr(retrieve, "cached_vectorstore", lambda: store)
    return store


def test_bm25_search_returns_k_results_with_scores() -> None:
    """BM25 returns k (Document, float) tuples ordered from highest score to lowest."""
    results = bm25_search("punishment for murder", k=5)
    assert len(results) == 5
    scores = [score for _, score in results]
    assert all(isinstance(doc, Document) and isinstance(score, float) and score > 0 for doc, score in results)
    assert scores == sorted(scores, reverse=True)


def test_dense_search_returns_k_results_with_scores(fake_store: FakeChromaStore) -> None:
    """Dense search returns k (Document, similarity) pairs ordered descending."""
    results = dense_search("punishment for murder", k=5)
    assert len(results) == 5
    scores = [score for _, score in results]
    assert all(isinstance(doc, Document) and 0.0 <= score <= 1.0 for doc, score in results)
    assert scores == sorted(scores, reverse=True)


def test_hybrid_search_returns_k_results_with_scores_and_ranks(fake_store: FakeChromaStore) -> None:
    """Hybrid search fuses dense + BM25 via RRF, attaches rank metadata and returns k hits."""
    results = hybrid_search("punishment for murder", k=5)
    assert len(results) == 5
    scores = [score for _, score in results]
    assert all(isinstance(doc, Document) and isinstance(score, float) and score > 0 for doc, score in results)
    assert scores == sorted(scores, reverse=True)
    assert all("dense_rank" in doc.metadata or "bm25_rank" in doc.metadata for doc, _ in results)


def test_exact_bns_103_boost_works(fake_store: FakeChromaStore) -> None:
    """Naming 'BNS 103' places chunk BNS-103 at rank 1 with BOOST_SCORE and boosted=True."""
    for query in ("BNS 103", "What does section 103 of BNS say?"):
        results = hybrid_search(query, k=5)
        top_doc, top_score = results[0]
        assert top_doc.metadata["chunk_id"] == "BNS-103"
        assert top_doc.metadata["boosted"] is True
        assert top_score == BOOST_SCORE


def test_apply_section_boost_handles_unrelated_and_missing_sections() -> None:
    """Explicit boost elevates BNS-103 even if absent from initial hits, and ignores unknown BNS 999."""
    lookup = chunks_by_id()
    initial = [(lookup["BNS-1"], 0.02), (lookup["BNS-2-p1"], 0.01)]
    boosted = apply_section_boost("Explain BNS 103", initial)
    assert boosted[0][0].metadata["chunk_id"] == "BNS-103"
    assert boosted[0][0].metadata["boosted"] is True

    assert explicit_sections("What does BNS 999 say?") == [("BNS", "999")]
    assert missing_explicit_sections("What does BNS 999 say?") is True
    assert apply_section_boost("What does BNS 999 say?", initial) == initial


def test_rrf_fuse_sums_reciprocal_ranks() -> None:
    """RRF scores equal sum of 1 / (RRF_K + rank) across ranked lists."""
    fused = rrf_fuse({"dense": ["BNS-103", "BNS-101"], "bm25": ["BNS-101", "BNS-103"]}, rrf_k=60)
    assert len(fused) == 2
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_fetch_chunks_and_rerank_fallback(fake_store: FakeChromaStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """fetch_chunks preserves requested order and rerank falls back cleanly when model is unavailable."""
    assert fetch_chunks([]) == []
    fetched = fetch_chunks(["BNS-318", "BNS-103"])
    assert [d.metadata["chunk_id"] for d in fetched] == ["BNS-318", "BNS-103"]

    monkeypatch.setattr(retrieve, "load_reranker", lambda: None)
    assert rerank("murder", [(fetched[0], 0.5)], k=1) is None

    class FakeCrossEncoder:
        def predict(self, pairs):
            return [0.2, 0.9]

    monkeypatch.setattr(retrieve, "load_reranker", lambda: FakeCrossEncoder())
    ranked = rerank("murder", [(fetched[0], 0.5), (fetched[1], 0.4)], k=2)
    assert ranked is not None and ranked[0][0].metadata["chunk_id"] == "BNS-103"
    assert ranked[0][0].metadata["rerank_score"] == pytest.approx(0.9)
