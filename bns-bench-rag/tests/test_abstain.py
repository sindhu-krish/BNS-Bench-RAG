"""Tests for abstention in the "full" mode and in generation.

Chroma, hybrid search and the LLM are replaced with stand-ins, so these run
without Ollama. Retrieval confidence is set directly through the fake dense
search.

Run:  pytest tests/test_abstain.py -v
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from eval.tune_threshold import best_threshold
from src import config, generate, pipeline
from src.retrieve import bm25_search, chunks_by_id


@pytest.fixture
def fake_retrieval(monkeypatch: pytest.MonkeyPatch):
    """Return a setter for the fake top dense similarity; also records LLM calls."""
    state = {"similarity": 0.9, "llm_calls": 0}
    monkeypatch.setattr(pipeline, "fetch_chunks",
                        lambda ids: [chunks_by_id()[i] for i in ids if i in chunks_by_id()])
    monkeypatch.setattr(pipeline, "dense_search",
                        lambda q, k=5: [(d, state["similarity"]) for d, _ in bm25_search(q, k)]
                        or [(chunks_by_id()["BNS-1"], state["similarity"])])
    monkeypatch.setattr(pipeline, "hybrid_search",
                        lambda q, k=5, dense_hits=None: bm25_search(q, k) or dense_hits[:k])

    def fake_answer(question, chunks, notes=None, old_sections=None):
        state["llm_calls"] += 1
        return {"answer": "Under Section 103 ...", "citations": [], "used_chunks": [], "abstained": False}

    monkeypatch.setattr(pipeline, "answer", fake_answer)
    return state


def test_low_confidence_abstains_without_llm(fake_retrieval: dict) -> None:
    """Below the threshold: exact reply, abstained=True, and the LLM is never called."""
    fake_retrieval["similarity"] = config.ABSTAIN_THRESHOLD - 0.1
    result = pipeline.ask("Who won IPL 2024?", mode="full")
    assert result["abstained"] is True
    assert result["answer"] == config.ABSTAIN_REPLY
    assert result["citations"] == []
    assert fake_retrieval["llm_calls"] == 0


def test_high_confidence_answers(fake_retrieval: dict) -> None:
    """At or above the threshold the LLM answers."""
    fake_retrieval["similarity"] = config.ABSTAIN_THRESHOLD + 0.1
    result = pipeline.ask("What is the punishment for murder?", mode="full")
    assert result["abstained"] is False
    assert fake_retrieval["llm_calls"] == 1
    assert result["confidence"] == pytest.approx(config.ABSTAIN_THRESHOLD + 0.1)


def test_mapped_section_means_full_confidence(fake_retrieval: dict) -> None:
    """An old reference the router maps gives confidence 1.0 even if dense similarity is low."""
    fake_retrieval["similarity"] = 0.0
    result = pipeline.ask("What replaced IPC 420?", mode="full")
    assert result["confidence"] == 1.0
    assert result["abstained"] is False


def test_old_law_offence_abstention_has_no_note(fake_retrieval: dict) -> None:
    """A low-confidence question with an old date still gets the exact reply, no note."""
    fake_retrieval["similarity"] = 0.0
    result = pipeline.ask("best laptop bought in 2022", mode="full")
    assert result["answer"] == config.ABSTAIN_REPLY


def test_llm_not_found_phrase_is_an_abstention(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the LLM itself says the sources don't answer, the result is the exact abstain reply."""
    fake_llm = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content="Not found in BNS/BNSS/BSA."))
    monkeypatch.setattr(generate, "get_llm", lambda: fake_llm)
    result = generate.answer("What is the GST rate?", [chunks_by_id()["BNS-103"]])
    assert result == {"answer": config.ABSTAIN_REPLY, "citations": [], "used_chunks": ["BNS-103"],
                      "abstained": True, "raw_answer": "Not found in BNS/BNSS/BSA."}


def test_confidence_prefers_reranker_score() -> None:
    """With reranker scores present, confidence is the top reranker score."""
    plan = {"mapped_sections": []}
    doc = Document(page_content="x", metadata={"chunk_id": "BNS-103", "rerank_score": 0.81})
    assert pipeline.confidence_of(plan, [(doc, 0.4)], [(doc, 0.03)]) == (0.81, "reranker")
    assert pipeline.confidence_of(plan, [(doc, 0.4)], [(Document(page_content="x", metadata={}), 0.03)]) \
        == (0.4, "dense")


def test_best_threshold_separates_groups() -> None:
    """The tuner picks a value between the groups when they separate cleanly."""
    threshold, accuracy, _ = best_threshold([0.62, 0.70, 0.75], [0.30, 0.41, 0.45])
    assert accuracy == 1.0 and 0.45 < threshold <= 0.62


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
