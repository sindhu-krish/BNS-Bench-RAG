"""Streamlit UI tests for app.py using AppTest (offline, no Ollama required).

Run:  pytest tests/test_app.py -v
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import streamlit as st
from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from src import config, generate, retrieve
from src.index import bm25_search as raw_bm25
from src.retrieve import chunks_by_id


class _FakeStore:
    """Offline Chroma stand-in for AppTest UI runs."""

    def similarity_search_with_score(self, query: str, k: int = 5) -> list[tuple[Document, float]]:
        lookup = chunks_by_id()
        if "murder" in query.lower():
            return [(lookup["BNS-103"], 0.15), (lookup["BNS-101"], 0.25)]
        model, ids = retrieve.cached_bm25()
        hits = raw_bm25(model, ids, query, k=k)
        return [(lookup[cid], 0.85) for cid, _ in hits] if hits else [(lookup[cid], 0.85) for cid in ids[:k]]

    def get(self, ids: list[str], include: list[str] | None = None) -> dict:
        lookup = chunks_by_id()
        found = [lookup[cid] for cid in ids if cid in lookup]
        return {
            "ids": [d.metadata["chunk_id"] for d in found],
            "documents": [d.page_content for d in found],
            "metadatas": [d.metadata for d in found],
        }


def test_app_chat_mode_switch_error_and_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    """App renders, answers with citations, abstains, handles Ollama errors, switches modes, and starts and reopens chats."""
    st.cache_resource.clear()
    monkeypatch.setattr(retrieve, "cached_vectorstore", lambda: _FakeStore())
    monkeypatch.setattr(
        generate,
        "get_llm",
        lambda: SimpleNamespace(
            invoke=lambda msgs: SimpleNamespace(
                content="Under BNS Section 103, murder carries death or life imprisonment."
            )
        ),
    )

    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception
    assert "BNS-Bench RAG" in at.title[0].value

    # 1. Grounded full-mode turn
    at.chat_input[0].set_value("Punishment for murder?").run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 2
    assert at.session_state["messages"][1]["result"]["abstained"] is False

    # 2. Out-of-scope abstention turn
    at.chat_input[0].set_value("Who won IPL 2024?").run()
    assert not at.exception
    assert at.session_state["messages"][3]["result"]["abstained"] is True

    # 3. Switch mode mid-chat to bm25 with unreachable LLM -> friendly error, no crash
    monkeypatch.setattr(
        generate,
        "get_llm",
        lambda: SimpleNamespace(invoke=lambda msgs: (_ for _ in ()).throw(ConnectionError("Ollama down"))),
    )
    at.selectbox(key="mode").set_value("bm25")
    at.chat_input[0].set_value("What is theft?").run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 6
    assert "ollama" in at.session_state["messages"][5]["content"].lower()

    # 4. New Chat opens an empty chat; the old one stays in History and can be reopened
    at.button(key="new_chat").click().run()
    assert not at.exception
    assert at.session_state["messages"] == []
    assert len(at.session_state["chats"]) == 2
    at.button(key="chat_1").click().run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 6
    st.cache_resource.clear()
