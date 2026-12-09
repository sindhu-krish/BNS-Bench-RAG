"""Tests for the citation and staleness logic in eval/run_eval.py (no Ollama needed).

Run:  pytest tests/test_eval.py -v
"""

from __future__ import annotations

import pytest

from eval.run_eval import cites_gold, extract_citations, gold_rank, is_stale


def gold(question: str, act: str, sections: list[str]) -> dict:
    """A minimal gold row."""
    return {"question": question, "gold_act": act, "gold_sections": sections}


@pytest.mark.parametrize("text, expected", [
    ("Under BNS Section 103, murder is punished with death.", [("BNS", "103")]),
    ("Section 103(2) of the BNS covers mob lynching.", [("BNS", "103")]),
    ("Murder is punishable under Section 302 of the Indian Penal Code.", [("IPC", "302")]),
    ("See BNSS 173 for FIRs.", [("BNSS", "173")]),
    ("Sec. 498A IPC is now BNS 85.", [("IPC", "498A"), ("BNS", "85")]),
    ("Section 63 deals with electronic records.", [(None, "63")]),
    ("IEA 65-B was replaced.", [("IEA", "65B")]),
    ("No section numbers here, only 2024 and 7 years.", []),
])
def test_extract_citations(text: str, expected: list) -> None:
    """References are found with their act, in every common form."""
    assert sorted(extract_citations(text), key=str) == sorted(expected, key=str)


def test_cites_gold_accepts_unqualified_and_alternatives() -> None:
    """Unqualified 'Section 86' counts, and any of several gold sections counts."""
    g = gold("What replaced 498A?", "BNS", ["85", "86"])
    assert cites_gold(g, [(None, "86")])
    assert not cites_gold(g, [("BNSS", "85")])


def test_stale_old_number_presented_as_current() -> None:
    """An IPC number the question never mentioned is stale."""
    g = gold("What is the punishment for murder?", "BNS", ["103"])
    assert is_stale(g, [("IPC", "302")])
    assert not is_stale(g, [("BNS", "103")])


def test_old_number_from_the_question_is_not_stale() -> None:
    """Restating the IPC section the user asked about is fine."""
    g = gold("What replaced IPC 420?", "BNS", ["318"])
    assert not is_stale(g, [("IPC", "420"), ("BNS", "318")])


def test_wrong_new_section_is_stale() -> None:
    """Citing only new-code sections that are not gold is stale."""
    g = gold("What is the punishment for theft?", "BNS", ["303"])
    assert is_stale(g, [("BNS", "305")])
    assert not is_stale(g, [])  # no citation at all is not stale (it is just uncited)


def test_gold_rank_handles_split_sections() -> None:
    """Parts of a split section match their section number."""
    g = gold("Definitions?", "BNS", ["2"])
    assert gold_rank(g, ["BNSS-2", "BNS-2-p2", "BNS-3"]) == 2
    assert gold_rank(g, ["BNS-3"]) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
