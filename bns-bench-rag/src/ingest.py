"""Parse the BNS, BNSS and BSA PDFs into one record per section.

Layout of the India Code PDFs (found with src/inspect_pdfs.py):
- pages 1-2: cover; then an "ARRANGEMENT OF SECTIONS" table of contents
  (plain, non-bold text); then the enacted text.
- a section starts with a bold run "103. Punishment for murder.—" followed by
  the body on the same line. The title is inline, not in the margin.
- chapter headings: a line "CHAPTER VI" followed by an upper-case title line.
  BSA also has "PART I" lines.
- sub-headings like "Of cheating" are full-line italic.
- noise: page number line, a 30 pt "IndiaCode" watermark, 9 pt footnotes at
  the page bottom, 6-7 pt superscript footnote markers inside the text.
- BNSS and BSA end with Schedules (tables/forms), and BNS ends with the
  Statement of Objects and Reasons; neither is a section, so parsing stops there.

Output: config.SECTIONS_JSON, a list of dicts with keys act, section_no,
title, chapter, chapter_title, page_start, page_end, text.

Run:  python -m src.ingest
"""

from __future__ import annotations

import json
import logging
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from src import config

logger = logging.getLogger(__name__)

ACT_FILES: dict[str, str] = config.ACT_FILES

FOOTNOTE_MAX_SIZE = 9.5      # a line whose largest span is this small is a footnote
SUPERSCRIPT_MAX_SIZE = 8.0   # spans this small inside body lines are footnote markers
WATERMARK_MIN_SIZE = 20.0    # the "IndiaCode" watermark

# "103. Punishment for murder.—(1) Whoever ..." / "2. Definitions. –– In this ..."
SECTION_RE = re.compile(
    r"^(?P<no>\d{1,3}[A-Z]{0,2})\.\s*(?P<title>.+?)\s*(?:—|––|–|--)\s*(?P<body>.*)$",
    re.DOTALL,
)
SECTION_NO_RE = re.compile(r"^\d{1,3}[A-Z]{0,2}\.")
CHAPTER_RE = re.compile(r"^CHAPTER\s+([IVXLC]+[A-Z]?)$")
PART_RE = re.compile(r"^PART\s+[IVXLC]+$")
# Where the enacted sections end: Schedules (BNSS, BSA) or the appended
# Statement of Objects and Reasons (BNS).
BODY_END_RE = re.compile(r"^((THE\s+)?([A-Z]+\s+)?SCHEDULE\b|STATEMENT OF OBJECTS AND REASONS)")
PARA_START_RE = re.compile(r"^(\([0-9a-zA-Z]{1,5}\)|Explanation|Illustration|Provided)")


@dataclass
class Line:
    """One visual line of body text with its page and styling."""

    page: int
    text: str
    bold_start: bool   # first non-blank span is bold
    all_italic: bool   # every non-blank span is italic


def clean_spaces(text: str) -> str:
    """Collapse runs of whitespace to single spaces and strip the ends."""
    return re.sub(r"\s+", " ", text).strip()


def line_from_spans(page: int, spans: list[dict]) -> Line | None:
    """Build a Line from PyMuPDF spans, or None if the line is noise."""
    visible = [s for s in spans if s["text"].strip()]
    if not visible:
        return None
    max_size = max(s["size"] for s in visible)
    if max_size < FOOTNOTE_MAX_SIZE or max_size > WATERMARK_MIN_SIZE:
        return None
    text = clean_spaces("".join(s["text"] for s in spans if s["size"] >= SUPERSCRIPT_MAX_SIZE))
    if not text or text.isdigit():
        return None
    body = [s for s in visible if s["size"] >= SUPERSCRIPT_MAX_SIZE] or visible
    return Line(
        page=page,
        text=text,
        bold_start=bool(body[0]["flags"] & 16),
        all_italic=all(s["flags"] & 2 for s in body),
    )


def extract_lines(pdf_path: Path) -> list[Line]:
    """Return all non-noise lines of a PDF in reading order, with page numbers."""
    lines: list[Line] = []
    with pymupdf.open(pdf_path) as doc:
        for pno, page in enumerate(doc, start=1):
            for block in page.get_text("dict", sort=True)["blocks"]:
                for raw in block.get("lines", []):
                    line = line_from_spans(pno, raw["spans"])
                    if line:
                        lines.append(line)
    logger.info("%s: %d lines after noise removal", pdf_path.name, len(lines))
    return lines


def is_section_start(line: Line) -> bool:
    """True if the line opens a new section (bold 'N.' run)."""
    return line.bold_start and bool(SECTION_NO_RE.match(line.text))


def body_start_index(lines: list[Line]) -> int:
    """Index of the first line of enacted text: the CHAPTER line before bold section 1."""
    first = next(i for i, ln in enumerate(lines) if is_section_start(ln) and ln.text.startswith("1."))
    for i in range(first, max(first - 10, -1), -1):
        if CHAPTER_RE.match(lines[i].text):
            return i
    return first


def body_end_index(lines: list[Line], start: int) -> int:
    """Index where the Schedules or the Statement of Objects begin (or len(lines))."""
    for i in range(start, len(lines)):
        if BODY_END_RE.match(lines[i].text) and not lines[i].bold_start:
            return i
    return len(lines)


def is_subheading(line: Line) -> bool:
    """True for italic group headings such as 'Of cheating'."""
    return line.all_italic and not line.text.endswith(".") and not line.text.startswith("(")


def append_text(parts: list[str], text: str) -> None:
    """Add a line to a section body, starting a new paragraph where the law does."""
    if parts and PARA_START_RE.match(text):
        parts.append("\n" + text)
    elif parts:
        parts.append(" " + text)
    else:
        parts.append(text)


def parse_sections(act: str, lines: list[Line]) -> list[dict]:
    """Split the enacted-text lines of one Act into section records."""
    start = body_start_index(lines)
    end = body_end_index(lines, start)
    sections: list[dict] = []
    chapter, chapter_title = "", ""
    current: dict | None = None
    parts: list[str] = []
    i = start
    while i < end:
        line = lines[i]
        chap = CHAPTER_RE.match(line.text)
        if chap:
            chapter = f"Chapter {chap.group(1)}"
            title_lines = []
            while i + 1 < end and lines[i + 1].text.isupper() and not is_section_start(lines[i + 1]):
                i += 1
                title_lines.append(lines[i].text)
            chapter_title = clean_spaces(" ".join(title_lines))
        elif PART_RE.match(line.text) or is_subheading(line):
            pass
        elif is_section_start(line):
            if current:
                current["text"] = "".join(parts).strip()
                sections.append(current)
            # join a couple of following lines in case the bold title wraps
            joined = " ".join(ln.text for ln in lines[i:i + 3])
            m = SECTION_RE.match(joined)
            no = SECTION_NO_RE.match(line.text).group(0).rstrip(".")
            title = clean_spaces(m.group("title")).rstrip(".") if m else ""
            current = {"act": act, "section_no": no, "title": title, "chapter": chapter,
                       "chapter_title": chapter_title, "page_start": line.page,
                       "page_end": line.page, "text": ""}
            parts = [line.text]
        elif current:
            append_text(parts, line.text)
            current["page_end"] = line.page
        i += 1
    if current:
        current["text"] = "".join(parts).strip()
        sections.append(current)
    logger.info("%s: %d sections", act, len(sections))
    return sections


def ingest_all(raw_dir: Path = config.RAW_DIR) -> list[dict]:
    """Parse every Act's PDF and return all section records."""
    records: list[dict] = []
    for act, filename in ACT_FILES.items():
        records.extend(parse_sections(act, extract_lines(raw_dir / filename)))
    return records


def save_sections(records: list[dict], path: Path = config.SECTIONS_JSON) -> None:
    """Write section records to JSON (UTF-8, indent=2)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("wrote %d sections to %s", len(records), path)


def numbering_problems(records: list[dict], act: str) -> tuple[list[int], list[str]]:
    """Return (missing numbers in 1..max, duplicated section_no) for one Act."""
    nos = [r["section_no"] for r in records if r["act"] == act]
    numeric = {int(re.match(r"\d+", n).group()) for n in nos}
    missing = sorted(set(range(1, max(numeric) + 1)) - numeric) if numeric else []
    dups = sorted((n for n, c in Counter(nos).items() if c > 1), key=lambda n: int(re.match(r"\d+", n).group()))
    return missing, dups


def find_section(records: list[dict], act: str, no: str) -> dict | None:
    """Return the record for act/section_no, or None."""
    return next((r for r in records if r["act"] == act and r["section_no"] == no), None)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    recs = ingest_all()
    save_sections(recs)
    expected = {"BNS": 358, "BNSS": 531, "BSA": 170}
    for act_name in ACT_FILES:
        count = sum(r["act"] == act_name for r in recs)
        missing_nos, dup_nos = numbering_problems(recs, act_name)
        logger.info("%-5s %4d sections (expected ~%d)  missing: %s  duplicated: %s",
                    act_name, count, expected[act_name], missing_nos or "none", dup_nos or "none")
    for act_name, sec in (("BNS", "103"), ("BNS", "318")):
        logger.info("\n--- %s %s ---\n%s", act_name, sec,
                    json.dumps(find_section(recs, act_name, sec), ensure_ascii=False, indent=2))
    assert "murder" in find_section(recs, "BNS", "103")["title"].lower()
    assert "cheating" in find_section(recs, "BNS", "318")["title"].lower()
    logger.info("ingest self-test OK")
