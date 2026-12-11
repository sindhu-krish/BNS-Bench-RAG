"""Query routing for BNS-Bench RAG: old-code references and the temporal rule.

route(query) returns a plan:
  old_refs          [("IPC", "420"), ...] found in the query
  mapped_sections   rows from mapping.lookup() for those refs
  offence_date      ISO date string of the offence (start of the period), or None
  offence_period    (start, end) ISO strings, e.g. a bare year covers Jan 1 - Dec 31
  applicable_code   "old" if the whole period is before config.CUTOFF_DATE,
                    "new" if it is on/after it, else "unknown" (no date, or a
                    period such as "in 2024" that straddles the cutoff)

Run:  python -m src.router
"""

from __future__ import annotations

import calendar
import logging
import re
import sys
from datetime import date, timedelta

from src import config
from src.mapping import lookup, normalise_act

logger = logging.getLogger(__name__)

CUTOFF = date.fromisoformat(config.CUTOFF_DATE)

# --- Old-code references --------------------------------------------------------

OLD_ACT = (r"(?:Indian\s+Penal\s+Code|I\.?\s?P\.?\s?C\.?|"
           r"Code\s+of\s+Criminal\s+Procedure|Cr\.?\s?P\.?\s?C\.?|"
           r"(?:Indian\s+)?Evidence\s+Act|IEA)")
SECTION_WORD = r"(?:sections?|sec\.?|s\.|u/s\.?)"
SECTION_NO = r"(\d{1,3}(?:-?[A-Z]{1,2})?)"
# "IPC 420", "IPC section 420", "Evidence Act s. 65B"
ACT_FIRST_RE = re.compile(rf"\b({OLD_ACT})\s*,?\s*(?:{SECTION_WORD}\s*)?{SECTION_NO}\b", re.IGNORECASE)
# "section 420 of IPC", "Sec. 498A IPC", "420 IPC", "u/s 438 of the Cr.P.C."
SECTION_FIRST_RE = re.compile(
    rf"(?:\b{SECTION_WORD}\s*)?\b{SECTION_NO}\s*(?:of\s+)?(?:the\s+)?({OLD_ACT})(?![A-Za-z])", re.IGNORECASE)


def clean_section(raw: str) -> str:
    """'498a' -> '498A', '65-B' -> '65B'."""
    return raw.replace("-", "").upper()


def detect_old_reference(query: str) -> list[tuple[str, str]]:
    """Return (old_act, old_section) pairs named in the query, in order, without duplicates."""
    found: list[tuple[int, str, str]] = []
    for m in ACT_FIRST_RE.finditer(query):
        found.append((m.start(), normalise_act(m.group(1)), clean_section(m.group(2))))
    for m in SECTION_FIRST_RE.finditer(query):
        found.append((m.start(), normalise_act(m.group(2)), clean_section(m.group(1))))
    refs = [(act, sec) for _, act, sec in sorted(found) if act]
    return list(dict.fromkeys(refs))


# --- Offence dates --------------------------------------------------------------------

MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
MONTH = r"(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?"

ISO_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
DMY_RE = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTH},?\s+(\d{{4}})\b", re.IGNORECASE)
MDY_RE = re.compile(rf"\b{MONTH}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.IGNORECASE)
MY_RE = re.compile(rf"\b{MONTH},?\s+(\d{{4}})\b", re.IGNORECASE)
# A bare year, but not the year in an Act's name ("Sanhita, 2023", "Act, 1872").
YEAR_RE = re.compile(r"(?<!Sanhita, )(?<!Sanhita )(?<!Adhiniyam, )(?<!Adhiniyam )(?<!Act, )(?<!Act )"
                     r"(?<!Code, )(?<!Code )\b(19[5-9]\d|20\d\d)\b", re.IGNORECASE)
AGO_RE = re.compile(r"\b(\d{1,2}|a|one|two|three|four|five)\s+(year|month|week|day)s?\s+ago\b", re.IGNORECASE)
WORD_NUM = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}

Period = tuple[date, date]


def month_period(year: int, month: int) -> Period:
    """First and last day of a month."""
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def shift_months(d: date, months: int) -> date:
    """`d` moved back by `months` (day clamped to the month's length)."""
    y, m = divmod(d.year * 12 + d.month - 1 - months, 12)
    return date(y, m + 1, min(d.day, calendar.monthrange(y, m + 1)[1]))


def relative_period(query: str, today: date) -> Period | None:
    """Periods for 'last year', 'this year', 'last month', 'yesterday', 'today', 'N units ago'."""
    q = query.lower()
    if "last year" in q or "previous year" in q:
        return date(today.year - 1, 1, 1), date(today.year - 1, 12, 31)
    if "this year" in q:
        return date(today.year, 1, 1), today
    if "last month" in q or "previous month" in q:
        prev = shift_months(today, 1)
        return month_period(prev.year, prev.month)
    if "yesterday" in q:
        return today - timedelta(days=1), today - timedelta(days=1)
    m = AGO_RE.search(q)
    if m:
        n = WORD_NUM.get(m.group(1), None) or int(m.group(1))
        unit = m.group(2)
        if unit == "year":
            return date(today.year - n, 1, 1), date(today.year - n, 12, 31)
        if unit == "month":
            d = shift_months(today, n)
            return month_period(d.year, d.month)
        d = today - timedelta(days=n * (7 if unit == "week" else 1))
        return d, d
    if re.search(r"\btoday\b", q):
        return today, today
    return None


def safe_date(year: int, month: int, day: int) -> date | None:
    """date(...) or None if the parts are not a real date."""
    try:
        return date(year, month, day)
    except ValueError:
        return None


def detect_offence_period(query: str, today: date | None = None) -> Period | None:
    """Return the (start, end) period the offence happened in, or None. Most precise form wins."""
    today = today or date.today()
    if m := ISO_RE.search(query):
        d = safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d:
            return d, d
    if m := DMY_RE.search(query):
        d = safe_date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))
        if d:
            return d, d
    if m := MDY_RE.search(query):
        d = safe_date(int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2)))
        if d:
            return d, d
    if m := MY_RE.search(query):
        year = int(m.group(2))
        if 1 <= year <= 9999:
            return month_period(year, MONTHS[m.group(1).lower()])
    if period := relative_period(query, today):
        return period
    if m := YEAR_RE.search(query):
        year = int(m.group(1))
        return date(year, 1, 1), date(year, 12, 31)
    return None


def detect_offence_date(query: str, today: date | None = None) -> date | None:
    """Return the offence date (start of the detected period), or None."""
    period = detect_offence_period(query, today)
    return period[0] if period else None


def applicable_code(period: Period | None) -> str:
    """'old' if the period ends before the cutoff, 'new' if it starts on/after it, else 'unknown'."""
    if period is None:
        return "unknown"
    start, end = period
    if end < CUTOFF:
        return "old"
    if start >= CUTOFF:
        return "new"
    return "unknown"


# --- Plan ---------------------------------------------------------------------------

def route(query: str, today: date | None = None) -> dict:
    """Build the routing plan for a query (see module docstring)."""
    refs = detect_old_reference(query)
    mapped = [row for act, sec in refs for row in lookup(act, sec)]
    period = detect_offence_period(query, today)
    plan = {
        "old_refs": refs,
        "mapped_sections": mapped,
        "offence_date": period[0].isoformat() if period else None,
        "offence_period": (period[0].isoformat(), period[1].isoformat()) if period else None,
        "applicable_code": applicable_code(period),
    }
    logger.info("route %r -> refs=%s mapped=%s date=%s code=%s", query, refs,
                [f"{r['new_act']} {r['new_section']}" for r in mapped], plan["offence_date"],
                plan["applicable_code"])
    return plan


def mapping_notes(plan: dict) -> list[str]:
    """Prompt lines such as 'IPC 420 corresponds to BNS 318(4).' for each mapped reference."""
    return [f"{r['old_act']} {r['old_section']} corresponds to {r['new_act']} {r['new_section']}"
            f"{r['new_subsection']}." for r in plan["mapped_sections"]]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    fixed_today = date(2026, 12, 9)
    for q in ("What replaced IPC 420?", "FIR under CrPC 154", "theft in 2022",
              "murder punishment", "Sec. 498A IPC committed on 15 March 2024",
              "u/s 438 of the Cr.P.C. last year", "Evidence Act s. 65-B", "IPC 377"):
        p = route(q, today=fixed_today)
        logger.info("  %-45s notes=%s", q, mapping_notes(p))
    assert route("What replaced IPC 420?")["mapped_sections"][0]["new_section"] == "318"
    logger.info("router self-test OK")
