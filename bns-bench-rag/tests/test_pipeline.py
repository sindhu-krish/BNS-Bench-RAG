"""End-to-end pipeline tests and edge-case tests for src/pipeline.py.

Fast tests run full pipeline orchestration (router -> mapping -> hybrid retrieval
-> prompt grounding -> citation formatting) against real statutes/BM25/SQLite with
lightweight stand-ins for Chroma embeddings and ChatOllama. Live-LLM end-to-end
tests are marked @pytest.mark.slow (skip with: pytest -m "not slow").

Run fast tests:  pytest tests/test_pipeline.py -m "not slow" -v
Run all tests:   pytest tests/test_pipeline.py -v
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.documents import Document

from src import config, generate, pipeline, retrieve
from src.index import bm25_search as raw_bm25
from src.retrieve import chunks_by_id


class _FakeVectorStore:
    """BM25-backed stand-in for ChromaDB so full-mode tests exercise real chunks."""

    def __init__(self, forced_distance: float | None = None) -> None:
        self.forced_distance = forced_distance

    def similarity_search_with_score(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        """Simulate bge-m3 dense cosine distances over real statute chunks."""
        lookup = chunks_by_id()
        q = query.lower()
        semantic_anchors = [
            ("murder", ["BNS-103", "BNS-101", "BNS-104", "BNS-105", "BNS-109"]),
            ("theft", ["BNS-303", "BNS-304", "BNS-305", "BNS-306", "BNS-307"]),
            ("cheating", ["BNS-318", "BNS-319", "BNS-316", "BNS-317", "BNS-320"]),
            ("420", ["BNS-318", "BNS-319", "BNS-316", "BNS-317", "BNS-320"]),
        ]
        for keyword, cids in semantic_anchors:
            if keyword in q:
                dist = self.forced_distance if self.forced_distance is not None else 0.15
                return [(lookup[cid], dist) for cid in cids[:k]]
        model, ids = retrieve.cached_bm25()
        hits = raw_bm25(model, ids, query, k=k)
        dist = self.forced_distance if self.forced_distance is not None else 0.85
        chosen = [cid for cid, _ in hits] if hits else ids[:k]
        return [(lookup[cid], dist) for cid in chosen]

    def get(self, ids: list[str], include: list[str] | None = None) -> dict:
        """Fetch real chunks by chunk_id."""
        lookup = chunks_by_id()
        found = [lookup[cid] for cid in ids if cid in lookup]
        return {
            "ids": [d.metadata["chunk_id"] for d in found],
            "documents": [d.page_content for d in found],
            "metadatas": [d.metadata for d in found],
        }


def _fake_llm_reply(messages: list) -> SimpleNamespace:
    """Return a deterministic grounded answer referencing the retrieved source."""
    user_text = messages[1].content
    if "BNS Section 103" in user_text:
        return SimpleNamespace(content="Under BNS Section 103, murder is punished with death or life imprisonment and fine.")
    if "BNS Section 318" in user_text:
        return SimpleNamespace(content="IPC 420 corresponds to BNS Section 318(4) for cheating and property delivery.")
    if "BNS Section 303" in user_text:
        return SimpleNamespace(content="Under BNS Section 303, theft is punishable with imprisonment and fine.")
    m = re.search(r"\[1\] ([A-Z]+) Section (\d+[A-Z]?)", user_text)
    if m:
        return SimpleNamespace(content=f"Under {m.group(1)} Section {m.group(2)}, the statute applies as stated.")
    return SimpleNamespace(content=config.ABSTAIN_MESSAGE)


@pytest.fixture
def full_mode_stubs(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Patch only the Chroma store and ChatOllama while running real pipeline/router/retrieve/generate."""
    state = {"llm_calls": 0, "store": _FakeVectorStore()}
    monkeypatch.setattr(retrieve, "cached_vectorstore", lambda: state["store"])

    def invoke(messages: list) -> SimpleNamespace:
        state["llm_calls"] += 1
        return _fake_llm_reply(messages)

    monkeypatch.setattr(generate, "get_llm", lambda: SimpleNamespace(invoke=invoke))
    return state


# --- Fast end-to-end tests of pipeline.ask(..., mode="full") ----------------------------

def test_full_mode_lookup_question(full_mode_stubs: dict) -> None:
    """In-scope lookup query retrieves BNS 103, cites [BNS Sec 103, p.47] and appends footer."""
    res = pipeline.ask("What is the punishment for murder?", mode="full")
    assert res["abstained"] is False
    assert res["citations"] and res["citations"][0]["section_no"] == "103"
    assert "[BNS Sec 103, p.47]" in res["answer"]
    assert res["answer"].endswith(config.ANSWER_FOOTER)
    assert full_mode_stubs["llm_calls"] == 1


def test_full_mode_ipc_conversion_question(full_mode_stubs: dict) -> None:
    """IPC 420 query maps to BNS 318 with confidence 1.0 and cites BNS 318."""
    res = pipeline.ask("What replaced IPC 420?", mode="full")
    assert res["abstained"] is False
    assert res["confidence"] == 1.0
    assert res["retrieved"][0]["chunk_id"] == "BNS-318"
    assert res["retrieved"][0]["mapped"] is True
    assert res["citations"][0]["section_no"] == "318"


def test_full_mode_date_rule_question(full_mode_stubs: dict) -> None:
    """Pre-cutoff offence date prepends OLD_LAW_NOTE while citing BNS 303 for reference."""
    res = pipeline.ask("Theft committed in 2022, which law applies?", mode="full")
    assert res["abstained"] is False
    assert res["route"]["applicable_code"] == "old"
    assert res["answer"].startswith(config.OLD_LAW_NOTE)
    assert res["citations"][0]["section_no"] == "303"


def test_full_mode_out_of_scope_abstains(full_mode_stubs: dict) -> None:
    """Out-of-scope query below threshold abstains cleanly without invoking the LLM."""
    res = pipeline.ask("Who won IPL 2024?", mode="full")
    assert res["abstained"] is True
    assert res["answer"] == config.ABSTAIN_REPLY
    assert res["citations"] == []
    assert full_mode_stubs["llm_calls"] == 0


# --- Edge cases (must NOT crash and must return a sensible message) ---------------------

@pytest.mark.parametrize("bad_input", ["", "   \t\n  "])
def test_edge_case_empty_and_whitespace_queries(bad_input: str) -> None:
    """Empty or whitespace-only questions return a sensible prompt without hitting Ollama."""
    for mode in ("full", "dense", "bm25", "hybrid", "no_rag"):
        res = pipeline.ask(bad_input, mode=mode)
        assert res["abstained"] is True
        assert isinstance(res["answer"], str) and res["answer"].strip()
        assert res["citations"] == []


def test_edge_case_2000_word_question(full_mode_stubs: dict) -> None:
    """A 2,000-word question is safely bounded and returns a valid grounded answer."""
    long_q = " ".join(["theft"] * 2000)
    res = pipeline.ask(long_q, mode="full")
    assert isinstance(res["answer"], str) and len(res["answer"].strip()) > 0
    assert res["abstained"] is False
    assert res["citations"]


def test_edge_case_emojis_and_special_characters(full_mode_stubs: dict) -> None:
    """Emojis and special characters do not crash tokenisation or regexes."""
    res = pipeline.ask("⚖️🔥 ❓ @@@ ### $$$ <script>alert(1)</script>", mode="full")
    assert isinstance(res["answer"], str) and len(res["answer"].strip()) > 0
    assert res["abstained"] is True


def test_edge_case_hindi_question(full_mode_stubs: dict) -> None:
    """Devanagari Hindi queries execute safely without encoding or regex errors."""
    hindi_q = "हत्या क सजा क्या है?"
    res_abstain = pipeline.ask(hindi_q, mode="full")
    assert isinstance(res_abstain["answer"], str) and len(res_abstain["answer"].strip()) > 0
    assert res_abstain["abstained"] is True

    # Simulate multilingual bge-m3 retrieving BNS-103 with high similarity:
    full_mode_stubs["store"] = _FakeVectorStore(forced_distance=0.2)
    res_hit = pipeline.ask(hindi_q, mode="full")
    assert isinstance(res_hit["answer"], str) and len(res_hit["answer"].strip()) > 0


def test_edge_case_nonexistent_section_bns_999(full_mode_stubs: dict) -> None:
    """Asking about a non-existent section ('BNS 999') abstains rather than citing a wrong section."""
    full_mode_stubs["store"] = _FakeVectorStore(forced_distance=0.2)
    res = pipeline.ask("What does BNS 999 say?", mode="full")
    assert res["abstained"] is True
    assert res["answer"] == config.ABSTAIN_REPLY
    assert res["citations"] == []
    assert full_mode_stubs["llm_calls"] == 0


def test_edge_case_ollama_unreachable_during_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Connection errors from the embedding/vectorstore client return a sensible message without crashing."""
    class BrokenStore:
        def similarity_search_with_score(self, query: str, k: int = 5):
            raise httpx.ConnectError("Connection refused", request=httpx.Request("POST", config.OLLAMA_URL))

    monkeypatch.setattr(retrieve, "cached_vectorstore", lambda: BrokenStore())
    for mode in ("full", "dense", "hybrid"):
        res = pipeline.ask("What is the punishment for murder?", mode=mode)
        assert res["abstained"] is True
        assert "ollama" in res["answer"].lower()
        assert res["citations"] == []


def test_edge_case_ollama_unreachable_during_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Connection errors from the ChatOllama client return a sensible message without crashing."""
    monkeypatch.setattr(retrieve, "cached_vectorstore", lambda: _FakeVectorStore())

    class BrokenLLM:
        def invoke(self, messages: list):
            raise ConnectionError("Ollama server offline")

    monkeypatch.setattr(generate, "get_llm", lambda: BrokenLLM())
    for mode in ("full", "bm25", "no_rag"):
        res = pipeline.ask("What is the punishment for murder?", mode=mode)
        assert res["abstained"] is True
        assert "ollama" in res["answer"].lower()
        assert res["citations"] == []


# --- Live End-to-End Tests (call real Ollama LLM + Chroma; skip with `-m "not slow"`) ---

@pytest.mark.slow
def test_live_full_lookup() -> None:
    """Live end-to-end lookup query in full mode cites BNS 103."""
    res = pipeline.ask("What is the punishment for murder?", mode="full")
    assert res["abstained"] is False
    assert any(c["act"] == "BNS" and c["section_no"] == "103" for c in res["citations"])
    assert config.ANSWER_FOOTER in res["answer"]


@pytest.mark.slow
def test_live_full_ipc_conversion() -> None:
    """Live end-to-end IPC conversion query maps IPC 420 to BNS 318."""
    res = pipeline.ask("What replaced IPC 420?", mode="full")
    assert res["abstained"] is False
    assert res["confidence"] == 1.0
    assert any(c["act"] == "BNS" and c["section_no"] == "318" for c in res["citations"])


@pytest.mark.slow
def test_live_full_date_rule() -> None:
    """Live end-to-end pre-cutoff query prepends the old-law note."""
    res = pipeline.ask("Theft committed in 2022, which law applies?", mode="full")
    assert res["abstained"] is False
    assert res["route"]["applicable_code"] == "old"
    assert res["answer"].startswith(config.OLD_LAW_NOTE)


@pytest.mark.slow
def test_live_full_out_of_scope_abstains() -> None:
    """Live end-to-end out-of-scope query abstains with ABSTAIN_REPLY."""
    res = pipeline.ask("Who won IPL 2024?", mode="full")
    assert res["abstained"] is True
    assert res["answer"] == config.ABSTAIN_REPLY
    assert res["citations"] == []
