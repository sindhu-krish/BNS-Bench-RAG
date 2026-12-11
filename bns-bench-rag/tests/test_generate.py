"""Unit tests for grounded generation, metadata citations and footer in src/generate.py.

Run:  pytest tests/test_generate.py -v
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from src import config, generate
from src.retrieve import chunks_by_id


def _patch_llm(monkeypatch: pytest.MonkeyPatch, reply_text: str) -> list:
    """Replace generate.get_llm with a fake recording sent messages."""
    recorded: list = []

    def invoke(messages):
        recorded.append(messages)
        return SimpleNamespace(content=reply_text)

    monkeypatch.setattr(generate, "get_llm", lambda: SimpleNamespace(invoke=invoke))
    return recorded


def test_citations_built_from_metadata_and_footer_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """Citations come strictly from retrieved metadata and answers include config.ANSWER_FOOTER."""
    lookup = chunks_by_id()
    chunks = [lookup["BNS-103"], lookup["BNS-101"]]
    _patch_llm(monkeypatch, "Under Section 103, murder is punishable with death or imprisonment for life.")

    result = generate.answer("What is the punishment for murder?", chunks)

    assert result["abstained"] is False
    assert len(result["citations"]) == 1
    cite = result["citations"][0]
    assert cite["act"] == "BNS"
    assert cite["section_no"] == "103"
    assert cite["page_start"] == lookup["BNS-103"].metadata["page_start"]
    assert cite["citation"] == f"[BNS Sec 103, p.{lookup['BNS-103'].metadata['page_start']}]"
    assert cite["citation"] in result["answer"]
    assert result["answer"].endswith(config.ANSWER_FOOTER)


def test_split_section_chunks_produce_single_citation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two parts of the same split section (BNS-2-p1 and BNS-2-p2) collapse to one citation."""
    lookup = chunks_by_id()
    chunks = [lookup["BNS-2-p1"], lookup["BNS-2-p2"]]
    _patch_llm(monkeypatch, "Section 2 defines key terms under the Sanhita.")

    result = generate.answer("What does BNS Section 2 cover?", chunks)

    assert len(result["citations"]) == 1
    assert result["citations"][0]["section_no"] == "2"


def test_citation_falls_back_to_top1_when_reply_names_no_section(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the reply answers faithfully without naming a section number, top-1 chunk is cited."""
    lookup = chunks_by_id()
    chunks = [lookup["BNS-103"], lookup["BNS-105"]]
    _patch_llm(monkeypatch, "Murder is punished with death or life imprisonment and a fine.")

    result = generate.answer("What is the punishment for murder?", chunks)

    assert result["abstained"] is False
    assert [c["section_no"] for c in result["citations"]] == ["103"]


def test_ungrounded_section_only_answer_triggers_abstention(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the LLM only cites a section absent from retrieved sources, answer() abstains with no footer."""
    lookup = chunks_by_id()
    _patch_llm(monkeypatch, "Under Section 302, murder carries death or life imprisonment.")

    result = generate.answer("What is the punishment for murder?", [lookup["BNS-103"]])

    assert result["abstained"] is True
    assert result["answer"] == config.ABSTAIN_REPLY
    assert result["citations"] == []
    assert config.ANSWER_FOOTER not in result["answer"]


def test_old_sections_whitelist_permits_mapping_explanation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mentioning a whitelisted old section alongside the mapped new section is not rejected."""
    lookup = chunks_by_id()
    _patch_llm(monkeypatch, "IPC Section 420 corresponds to BNS Section 318 for cheating.")

    result = generate.answer(
        "What replaced IPC 420?",
        [lookup["BNS-318"]],
        notes=["IPC 420 corresponds to BNS 318(4)."],
        old_sections={"420"},
    )

    assert result["abstained"] is False
    assert result["citations"][0]["section_no"] == "318"


def test_format_sources_and_question_truncation_respect_budgets() -> None:
    """Long sources and 2,000-word questions are bounded within config word budgets."""
    long_chunk = Document(
        page_content="[BNS Section 103 - Punishment for murder | Chapter VI]\n" + " ".join(["word"] * 4000),
        metadata={"act": "BNS", "section_no": "103", "title": "Punishment for murder", "page_start": 47},
    )
    formatted = generate.format_sources([long_chunk])
    assert len(formatted.split()) <= config.MAX_SOURCE_WORDS + 15

    msgs = generate.build_messages(" ".join(["theft"] * 2000), [long_chunk])
    assert len(msgs[1].content.split()) <= config.MAX_SOURCE_WORDS + config.MAX_QUESTION_WORDS + 25


def test_answer_without_sources_and_empty_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """no_rag baseline helper and empty-chunk answer() both behave cleanly."""
    assert generate.answer("What is theft?", [])["abstained"] is True
    _patch_llm(monkeypatch, "Section 302 IPC applies.")
    out = generate.answer_without_sources("What is murder?")
    assert out["citations"] == [] and out["used_chunks"] == [] and out["abstained"] is False
