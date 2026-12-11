"""Unit tests for PDF parsing and section extraction in src/ingest.py.

Run:  pytest tests/test_ingest.py -v
"""

from __future__ import annotations

import pytest

from src import config
from src.ingest import clean_spaces, find_section, ingest_all, numbering_problems
from src.inspect_pdfs import find_section_starts, page_char_counts


@pytest.fixture(scope="module")
def parsed_sections() -> list[dict]:
    """Parse all three official PDFs once per module."""
    return ingest_all()


def test_section_count_ranges(parsed_sections: list[dict]) -> None:
    """Each Act yields its expected number of enacted sections within tight bounds."""
    counts = {act: sum(1 for r in parsed_sections if r["act"] == act) for act in ("BNS", "BNSS", "BSA")}
    assert 350 <= counts["BNS"] <= 365
    assert 520 <= counts["BNSS"] <= 540
    assert 160 <= counts["BSA"] <= 180
    assert len(parsed_sections) == counts["BNS"] + counts["BNSS"] + counts["BSA"]


def test_bns_103_is_murder(parsed_sections: list[dict]) -> None:
    """BNS Section 103 parses with its murder title and punishment text."""
    sec = find_section(parsed_sections, "BNS", "103")
    assert sec is not None
    assert "murder" in sec["title"].lower()
    assert "imprisonment for life" in sec["text"].lower()


def test_no_empty_texts_or_metadata(parsed_sections: list[dict]) -> None:
    """Every parsed record has non-empty text, title, chapter and valid page bounds."""
    for rec in parsed_sections:
        assert rec["act"] in {"BNS", "BNSS", "BSA"}
        assert rec["section_no"].strip()
        assert rec["title"].strip()
        assert rec["text"].strip()
        assert 1 <= rec["page_start"] <= rec["page_end"]


def test_no_missing_or_duplicate_section_numbers(parsed_sections: list[dict]) -> None:
    """Section numbering across all three Acts is contiguous with no duplicates."""
    for act in ("BNS", "BNSS", "BSA"):
        missing, dups = numbering_problems(parsed_sections, act)
        assert missing == []
        assert dups == []


def test_clean_spaces_normalises_whitespace() -> None:
    """Runs of spaces, tabs and newlines collapse cleanly."""
    assert clean_spaces("  103.\tPunishment\n\n  for murder  ") == "103. Punishment for murder"


def test_inspect_pdfs_helpers_find_bns_text_and_sections() -> None:
    """inspect_pdfs reports full text layers and section-start lines on BNS.pdf."""
    import pymupdf

    with pymupdf.open(config.RAW_DIR / config.ACT_FILES["BNS"]) as doc:
        counts = page_char_counts(doc)
        starts = find_section_starts(doc, limit=5)
    assert len(counts) > 100 and all(c > 0 for c in counts)
    assert len(starts) == 5 and starts[0][1].startswith("1.")
