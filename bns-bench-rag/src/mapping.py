"""Old-to-new section mapping: IPC/CrPC/IEA -> BNS/BNSS/BSA.

The hand-curated source is config.MAPPING_CSV. load_mapping() copies it into
SQLite (config.MAPPING_DB, table section_map); lookup() queries it with
forgiving input such as "ipc 420", "IPC-420", "Sec 420 IPC" or "s. 438 CrPC".

Run:  python -m src.mapping
"""

from __future__ import annotations

import csv
import json
import logging
import re
import sqlite3
import sys
from pathlib import Path

from src import config

logger = logging.getLogger(__name__)

TABLE = "section_map"
COLUMNS: tuple[str, ...] = ("old_act", "old_section", "new_act", "new_section",
                            "new_subsection", "subject", "verified")

# Spellings people use for the old codes, mapped to the canonical act name.
ACT_ALIASES: dict[str, str] = {
    "IPC": "IPC", "INDIANPENALCODE": "IPC",
    "CRPC": "CrPC", "CRIMINALPROCEDURECODE": "CrPC", "CODEOFCRIMINALPROCEDURE": "CrPC",
    "IEA": "IEA", "EVIDENCEACT": "IEA", "INDIANEVIDENCEACT": "IEA",
}
SECTION_TOKEN_RE = re.compile(r"\b(\d{1,3}[A-Z]{0,2})\b")
SECTION_WORDS_RE = re.compile(r"\b(SECTIONS?|SECS?|S|U/S|US)\b\.?")
NON_SUFFIX_WORDS: frozenset[str] = frozenset({
    "OF", "IN", "ON", "AT", "TO", "BY", "IS", "OR", "AS", "IF", "NO", "AN",
    "UP", "SO", "IT", "HE", "WE", "ME", "MY", "DO", "GO", "US",
})


def normalise_act(text: str) -> str | None:
    """Return the canonical old act name found in `text`, or None."""
    squashed = re.sub(r"[^A-Z]", "", text.upper())
    for alias in sorted(ACT_ALIASES, key=len, reverse=True):
        if alias in squashed:
            return ACT_ALIASES[alias]
    return None


def normalise_section(text: str) -> str | None:
    """Return the section number in `text` ('420', '304B'), or None."""
    cleaned = SECTION_WORDS_RE.sub(" ", text.upper().replace("-", " ").replace("_", " "))
    cleaned = re.sub(
        r"(\d)\s+([A-Z]{1,2})\b(?!\w)",
        lambda m: f"{m.group(1)}{m.group(2)}" if m.group(2) not in NON_SUFFIX_WORDS else m.group(0),
        cleaned,
    )  # "304 B" -> "304B", without absorbing words like "of" or "in"
    for token in SECTION_TOKEN_RE.findall(cleaned):
        if token[0].isdigit():
            return token
    return None


def parse_reference(old_act: str, old_section: str = "") -> tuple[str, str]:
    """Split loose input into (canonical act, section). Raises ValueError if unclear.

    Both arguments may hold the whole reference, e.g. lookup("Sec 420 IPC").
    """
    combined = f"{old_act} {old_section}"
    act = normalise_act(combined)
    # strip act names before looking for the number, so "IEA" etc. don't interfere
    no_act = re.sub(r"(?i)\b(ipc|crpc|cr\.p\.c\.?|iea)\b", " ", combined)
    section = normalise_section(no_act)
    if not act or not section:
        raise ValueError(f"Cannot read an old act and section from {combined.strip()!r}")
    return act, section


def read_csv(path: Path = config.MAPPING_CSV) -> list[dict]:
    """Read mapping.csv into a list of row dicts."""
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_mapping(csv_path: Path = config.MAPPING_CSV, db_path: Path = config.MAPPING_DB) -> int:
    """Rebuild the section_map table from the CSV. Returns the number of rows."""
    rows = read_csv(csv_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
        conn.execute(f"CREATE TABLE {TABLE} ({', '.join(c + ' TEXT' for c in COLUMNS)})")
        conn.execute(f"CREATE INDEX idx_old ON {TABLE} (old_act, old_section)")
        conn.executemany(
            f"INSERT INTO {TABLE} VALUES ({', '.join('?' for _ in COLUMNS)})",
            [tuple(row.get(c, "") for c in COLUMNS) for row in rows],
        )
    logger.info("loaded %d mappings into %s", len(rows), db_path)
    return len(rows)


def lookup(old_act: str, old_section: str = "", db_path: Path = config.MAPPING_DB) -> list[dict]:
    """Return the new-law rows for an old section; [] if unmapped.

    Accepts loose input: lookup("ipc", "420"), lookup("IPC-420"), lookup("Sec 420 IPC").
    """
    act, section = parse_reference(old_act, old_section)
    if not db_path.exists():
        load_mapping(db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"SELECT * FROM {TABLE} WHERE old_act = ? AND UPPER(old_section) = ?",
            (act, section.upper()),
        ).fetchall()
    return [dict(r) for r in rows]


def missing_new_sections(rows: list[dict], sections_path: Path = config.SECTIONS_JSON) -> list[dict]:
    """Return mapping rows whose new_act/new_section is not in sections.json."""
    sections = json.loads(sections_path.read_text(encoding="utf-8"))
    known = {(s["act"], s["section_no"]) for s in sections}
    return [r for r in rows if (r["new_act"], r["new_section"]) not in known]


def section_titles(sections_path: Path = config.SECTIONS_JSON) -> dict[tuple[str, str], str]:
    """Return {(act, section_no): title} from sections.json."""
    sections = json.loads(sections_path.read_text(encoding="utf-8"))
    return {(s["act"], s["section_no"]): s["title"] for s in sections}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    load_mapping()

    for query in (("ipc 420",), ("IPC-420",), ("Sec 420 IPC",), ("s. 438 CrPC",),
                  ("IEA", "65-B"), ("Section 304 B of the Indian Penal Code",), ("IPC", "377")):
        hits = lookup(*query)
        logger.info("%-42r -> %s", " ".join(query),
                    [f"{h['new_act']} {h['new_section']}{h['new_subsection']}" for h in hits] or "no mapping")
    assert lookup("ipc 420") == lookup("IPC-420") == lookup("Sec 420 IPC")
    assert lookup("IPC", "302")[0]["new_section"] == "103"

    all_rows = read_csv()
    bad = missing_new_sections(all_rows)
    logger.info("\nCross-check: %d of %d mapped new sections not found in sections.json", len(bad), len(all_rows))
    for row in bad:
        logger.info("  MISSING %s %s -> %s %s", row["old_act"], row["old_section"], row["new_act"], row["new_section"])

    titles = section_titles()
    logger.info("\n%-12s %-14s %-1s  %-48s | %s", "old", "new", "v", "subject (CSV)", "title in sections.json")
    for row in all_rows:
        logger.info("%-12s %-14s %-1s  %-48.48s | %.60s",
                    f"{row['old_act']} {row['old_section']}",
                    f"{row['new_act']} {row['new_section']}{row['new_subsection']}",
                    "Y" if row["verified"] == "yes" else "n", row["subject"],
                    titles.get((row["new_act"], row["new_section"]), "<NOT FOUND>"))
    logger.info("mapping self-test %s", "OK" if not bad else "found missing sections")
