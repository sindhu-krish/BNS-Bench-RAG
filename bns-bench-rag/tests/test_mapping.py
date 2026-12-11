"""Unit tests for old-to-new section lookup and normalisation in src/mapping.py.

Run:  pytest tests/test_mapping.py -v
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.mapping import load_mapping, lookup, missing_new_sections, parse_reference, read_csv


@pytest.mark.parametrize("query_args, expected_act, expected_section", [
    (("ipc 420",), "BNS", "318"),
    (("IPC-420",), "BNS", "318"),
    (("Sec 420 IPC",), "BNS", "318"),
    (("section 420 of the Indian Penal Code",), "BNS", "318"),
    (("IPC", "302"), "BNS", "103"),
    (("s. 438 CrPC",), "BNSS", "482"),
    (("IEA", "65-B"), "BSA", "63"),
    (("Section 304 B of the Indian Penal Code",), "BNS", "80"),
])
def test_lookup_normalisation(query_args: tuple[str, ...], expected_act: str, expected_section: str) -> None:
    """Loose old-code inputs normalise consistently to the canonical new section."""
    hits = lookup(*query_args)
    assert hits
    assert hits[0]["new_act"] == expected_act
    assert hits[0]["new_section"] == expected_section


def test_lookup_multiple_targets_for_ipc_498a() -> None:
    """IPC 498A maps cleanly to both BNS 85 and BNS 86."""
    hits = lookup("Sec. 498A IPC")
    assert [(h["new_act"], h["new_section"]) for h in hits] == [("BNS", "85"), ("BNS", "86")]


def test_unknown_section_returns_empty_list() -> None:
    """Unmapped or non-existent old sections return [] rather than raising."""
    assert lookup("IPC", "377") == []
    assert lookup("IPC", "999") == []
    assert lookup("CrPC", "999") == []


def test_unparseable_reference_raises_value_error() -> None:
    """Input missing an identifiable act or section number raises ValueError."""
    with pytest.raises(ValueError):
        parse_reference("punishment for murder")


def test_all_csv_mappings_exist_in_sections_json() -> None:
    """Every new_act/new_section in mapping.csv resolves to a parsed statute section."""
    rows = read_csv()
    assert len(rows) >= 100
    assert missing_new_sections(rows) == []


def test_load_mapping_builds_queryable_sqlite_db(tmp_path: Path) -> None:
    """load_mapping writes a fresh SQLite DB that lookup() can query directly."""
    db_file = tmp_path / "mapping.db"
    count = load_mapping(db_path=db_file)
    assert count == len(read_csv())
    hits = lookup("IPC 420", db_path=db_file)
    assert hits and hits[0]["new_section"] == "318"
