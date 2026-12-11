"""Tests for src.router and the "full" pipeline mode.

Router tests need only mapping.db. The full-mode tests replace Chroma,
hybrid search and the LLM with stand-ins, so they run without Ollama.

Run:  pytest tests/test_router.py -v
"""

from __future__ import annotations

from datetime import date

import pytest

from src import config, pipeline
from src.retrieve import bm25_search, chunks_by_id
from src.router import detect_offence_date, detect_old_reference, mapping_notes, route

TODAY = date(2026, 12, 9)  # fixed so "last year" etc. are stable


def new_sections(plan: dict) -> list[str]:
    """'BNS 318' style labels of a plan's mapped sections."""
    return [f"{r['new_act']} {r['new_section']}" for r in plan["mapped_sections"]]


# --- Old references and mapping --------------------------------------------------------

@pytest.mark.parametrize("query, refs, mapped", [
    ("What replaced IPC 420?", [("IPC", "420")], ["BNS 318"]),
    ("FIR under CrPC 154", [("CrPC", "154")], ["BNSS 173"]),
    ("section 420 of IPC", [("IPC", "420")], ["BNS 318"]),
    ("Sec. 498A IPC", [("IPC", "498A")], ["BNS 85", "BNS 86"]),
    ("Is 420 IPC bailable?", [("IPC", "420")], ["BNS 318"]),
    ("anticipatory bail u/s 438 of the Cr.P.C.", [("CrPC", "438")], ["BNSS 482"]),
    ("Evidence Act section 65B certificate", [("IEA", "65B")], ["BSA 63"]),
    ("IEA 65-B electronic record", [("IEA", "65B")], ["BSA 63"]),
    ("Indian Penal Code section 302", [("IPC", "302")], ["BNS 103"]),
    ("IPC 302 and IPC 307", [("IPC", "302"), ("IPC", "307")], ["BNS 103", "BNS 109"]),
    ("murder punishment", [], []),
    ("What does BNS 103 say?", [], []),
    ("IPC 377", [("IPC", "377")], []),  # no BNS equivalent in the mapping
])
def test_old_references(query: str, refs: list, mapped: list) -> None:
    """Old-code references are found in every supported form and mapped."""
    plan = route(query, today=TODAY)
    assert plan["old_refs"] == refs
    assert new_sections(plan) == mapped


def test_mapping_note_text() -> None:
    """The prompt note states the correspondence."""
    assert mapping_notes(route("What replaced IPC 420?", today=TODAY)) == ["IPC 420 corresponds to BNS 318(4)."]


def test_detect_old_reference_ignores_plain_numbers() -> None:
    """Numbers without an old act name are not references."""
    assert detect_old_reference("theft of 420 rupees in 2022") == []


# --- Offence dates and the temporal rule --------------------------------------------------

@pytest.mark.parametrize("query, offence_date, code", [
    ("theft in 2022", "2022-01-01", "old"),
    ("murder committed on 15 March 2024", "2024-03-15", "old"),
    ("assault on 2024-08-10", "2024-08-10", "new"),
    ("offence on March 15, 2025", "2025-03-15", "new"),
    ("cheating in June 2024", "2024-06-01", "old"),
    ("cheating in July 2024", "2024-07-01", "new"),
    ("robbery in 2024", "2024-01-01", "unknown"),  # the year straddles 1 July 2024
    ("theft last year", "2025-01-01", "new"),
    ("theft this year", "2026-01-01", "new"),
    ("theft last month", "2026-11-01", "new"),
    ("theft yesterday", "2026-12-08", "new"),
    ("theft today", "2026-12-09", "new"),
    ("assault 2 months ago", "2026-10-01", "new"),
    ("dowry death 3 years ago", "2023-01-01", "old"),
    ("murder punishment", None, "unknown"),
    ("Bharatiya Nyaya Sanhita, 2023 section 103", None, "unknown"),  # act year, not an offence date
    ("Indian Evidence Act, 1872 section 65B", None, "unknown"),
    ("offence in May 0000", None, "unknown"),
])
def test_offence_dates(query: str, offence_date: str | None, code: str) -> None:
    """Dates are parsed and the cutoff rule picks old/new/unknown."""
    plan = route(query, today=TODAY)
    assert plan["offence_date"] == offence_date
    assert plan["applicable_code"] == code


def test_detect_offence_date_returns_date() -> None:
    """detect_offence_date returns a datetime.date."""
    assert detect_offence_date("on 15 March 2024") == date(2024, 3, 15)
    assert detect_offence_date("no date here") is None


# --- Full pipeline mode (no Ollama) ----------------------------------------------------

@pytest.fixture
def fake_full_mode(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Run 'full' with Chroma -> sections.json, hybrid -> BM25, and a recording fake LLM."""
    calls: dict = {}
    monkeypatch.setattr(pipeline, "fetch_chunks",
                        lambda ids: [chunks_by_id()[i] for i in ids if i in chunks_by_id()])
    monkeypatch.setattr(pipeline, "dense_search", lambda q, k=5: [(d, 0.9) for d, _ in bm25_search(q, k)])
    monkeypatch.setattr(pipeline, "hybrid_search", lambda q, k=5, dense_hits=None: bm25_search(q, k))

    def fake_answer(question, chunks, notes=None, old_sections=None):
        calls.update(chunks=[c.metadata["chunk_id"] for c in chunks], notes=notes, old_sections=old_sections)
        return {"answer": "Cheating is punished under Section 318.", "citations": [], "used_chunks": [],
                "abstained": False}

    monkeypatch.setattr(pipeline, "answer", fake_answer)
    return calls


def test_full_mode_puts_mapped_section_first(fake_full_mode: dict) -> None:
    """Mapped new sections lead the context and the prompt carries the mapping note."""
    result = pipeline.ask("What replaced IPC 420?", mode="full")
    assert fake_full_mode["chunks"][0] == "BNS-318"
    assert fake_full_mode["notes"] == ["IPC 420 corresponds to BNS 318(4)."]
    assert fake_full_mode["old_sections"] == {"420"}
    assert result["retrieved"][0]["mapped"] is True
    assert result["route"]["old_refs"] == [("IPC", "420")]
    assert not result["answer"].startswith("Note:")


def test_full_mode_adds_old_law_note(fake_full_mode: dict) -> None:
    """An offence before the cutoff gets the old-law note in front of the answer."""
    result = pipeline.ask("IPC 420 cheating committed in 2022", mode="full")
    assert result["answer"].startswith(config.OLD_LAW_NOTE)
    assert result["route"]["applicable_code"] == "old"


def test_old_law_note_never_added_to_abstention() -> None:
    """The exact abstain message stays exact."""
    plan = {"applicable_code": "old"}
    out = pipeline.with_old_law_note({"answer": config.ABSTAIN_REPLY, "abstained": True}, plan)
    assert out["answer"] == config.ABSTAIN_REPLY


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
