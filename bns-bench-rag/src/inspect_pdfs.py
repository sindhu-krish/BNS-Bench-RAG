"""Inspect the raw statute PDFs before writing the section parser.

For each of BNS.pdf, BNSS.pdf and BSA.pdf in config.RAW_DIR this logs:
page count, pages with little or no text layer, the raw text of sample
pages, and the first lines that look like section starts.

Run:  python -m src.inspect_pdfs
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import pymupdf as fitz  # PyMuPDF; the bare `fitz` import name is deprecated

from src import config

logger = logging.getLogger(__name__)

PDF_NAMES: tuple[str, ...] = tuple(config.ACT_FILES.values())
SAMPLE_PAGES: tuple[int, ...] = (1, 5, 20)  # 1-based page numbers
MIN_CHARS: int = 50
MAX_MATCHES: int = 15

# Broad, exploratory pattern: "103. Punishment for murder." or "103. (1) Whoever..."
SECTION_START = re.compile(r"^\s*(\d{1,3}[A-Z]?)\.\s+(\(\d+\)\s+)?\S")


def page_char_counts(doc: fitz.Document) -> list[int]:
    """Return the number of non-whitespace characters on each page."""
    return [len("".join(page.get_text().split())) for page in doc]


def report_text_layer(name: str, doc: fitz.Document) -> None:
    """Log page count and warn about pages that look scanned."""
    counts = page_char_counts(doc)
    sparse = [i + 1 for i, c in enumerate(counts) if c < MIN_CHARS]
    logger.info("%s: %d pages, %d with a text layer", name, len(counts),
                len(counts) - len(sparse))
    if sparse:
        logger.warning("%s: %d page(s) under %d chars (scanned or blank?): %s",
                       name, len(sparse), MIN_CHARS, sparse[:30])


def show_sample_pages(name: str, doc: fitz.Document) -> None:
    """Log the raw text of the sample pages that exist."""
    for pno in SAMPLE_PAGES:
        if pno > doc.page_count:
            logger.info("%s: page %d does not exist", name, pno)
            continue
        text = doc[pno - 1].get_text()
        logger.info("\n===== %s page %d (raw) =====\n%s", name, pno, text)


def find_section_starts(doc: fitz.Document, limit: int = MAX_MATCHES) -> list[tuple[int, str]]:
    """Return up to `limit` (page, line) pairs that look like section starts."""
    hits: list[tuple[int, str]] = []
    for pno, page in enumerate(doc, start=1):
        for line in page.get_text().splitlines():
            if SECTION_START.match(line):
                hits.append((pno, line.strip()))
                if len(hits) >= limit:
                    return hits
    return hits


def inspect_pdf(path: Path) -> None:
    """Run all checks on one PDF."""
    with fitz.open(path) as doc:
        report_text_layer(path.name, doc)
        show_sample_pages(path.name, doc)
        logger.info("\n----- %s: first %d section-like lines -----", path.name, MAX_MATCHES)
        for pno, line in find_section_starts(doc):
            logger.info("  p.%-4d %s", pno, line[:110])


def main() -> int:
    """Inspect every expected PDF; return 1 if any is missing."""
    missing = [n for n in PDF_NAMES if not (config.RAW_DIR / n).is_file()]
    for name in missing:
        logger.error("Missing %s in %s", name, config.RAW_DIR)
    for name in PDF_NAMES:
        if name not in missing:
            inspect_pdf(config.RAW_DIR / name)
    return 1 if missing else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    sys.exit(main())
