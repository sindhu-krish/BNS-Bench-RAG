"""Evaluate BNS-Bench RAG modes on eval/gold_set.csv.

For each mode, pipeline.ask() is run on every gold question and the outputs are
appended to eval/results/raw_<mode>.jsonl (one line per question, written as it
finishes, so a crashed run resumes where it stopped). Metrics are then computed
from the raw files and written to eval/results/summary.csv.

Metrics (in-scope = should_abstain "no"; a gold_section like "85;86" means any
of them counts):
  hit@1, hit@5, mrr   gold act+section among the retrieved chunks (in-scope rows,
                      not for no_rag)
  citation_acc        share of in-scope rows whose LLM text names the gold
                      section. Only the model's own text (raw_answer) is read;
                      citations added by code are excluded, so no_rag is
                      compared fairly. Unanswered (abstained) rows count as wrong.
  stale_rate          share of answered in-scope rows that cite an
                      IPC/CrPC/IEA section the question did not mention (an old
                      number presented as current), or that cite new-code
                      sections none of which is gold
  abstain_precision,  abstained vs should_abstain, over all rows
  abstain_recall
  latency_median_ms, latency_p95_ms

Run from bns-bench-rag/:
  python -m eval.run_eval --limit 5         # quick dry run on the first 5 questions
  python -m eval.run_eval                   # all questions, resuming raw files
  python -m eval.run_eval --fresh           # delete raw files and start over
  python -m eval.run_eval --modes no_rag full
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.pipeline import ask
from src.retrieve import IndexNotBuiltError
from src.router import detect_old_reference

logger = logging.getLogger(__name__)

EVAL_DIR = config.EVAL_DIR
GOLD_CSV = config.GOLD_CSV
RESULTS_DIR = config.EVAL_RESULTS_DIR
SUMMARY_CSV = config.SUMMARY_CSV
ALL_MODES: list[str] = ["no_rag", "dense", "hybrid", "full"]
OLD_ACTS = {"IPC", "CrPC", "IEA"}

# --- Citation extraction ----------------------------------------------------------------

ACT_NAMES = [  # longest first, so "BNSS" wins over "BNS"
    (r"Bharatiya\s+Nagarik\s+Suraksha\s+Sanhita|BNSS", "BNSS"),
    (r"Bharatiya\s+Nyaya\s+Sanhita|BNS", "BNS"),
    (r"Bharatiya\s+Sakshya\s+Adhiniyam|BSA", "BSA"),
    (r"Indian\s+Penal\s+Code|I\.?P\.?C\.?", "IPC"),
    (r"Code\s+of\s+Criminal\s+Procedure|Cr\.?\s?P\.?\s?C\.?", "CrPC"),
    (r"(?:Indian\s+)?Evidence\s+Act|IEA", "IEA"),
]
ACT_ALT = "|".join(f"(?:{p})" for p, _ in ACT_NAMES)
NUM = r"(\d{1,3}(?:-?[A-Z]{1,2})?)(?![\d])"
SEC_WORD = r"(?:sections?|sec\.?|s\.|u/s\.?)"
# "BNS 103", "BNS Section 103", "IPC, s. 420"
ACT_FIRST_RE = re.compile(rf"\b({ACT_ALT})\s*,?\s*(?:{SEC_WORD}\s*)?{NUM}", re.IGNORECASE)
# "Section 103", "Section 103(2) of the BNS", "Sec. 420 IPC"
SEC_FIRST_RE = re.compile(
    rf"\b{SEC_WORD}\s*{NUM}(?:\s*\(\w+\))*(?:\s*(?:of\s+)?(?:the\s+)?({ACT_ALT}))?", re.IGNORECASE)


def canonical_act(text: str | None) -> str | None:
    """Map an act name or abbreviation in the answer to BNS/BNSS/BSA/IPC/CrPC/IEA."""
    if not text:
        return None
    for pattern, name in ACT_NAMES:
        if re.fullmatch(pattern, text.strip(), re.IGNORECASE):
            return name
    return None


def extract_citations(text: str) -> list[tuple[str | None, str]]:
    """Return (act or None, section) for every section reference in `text`, without duplicates.

    An unqualified "Section 103" gives (None, "103") unless the same number is
    also cited with an act elsewhere in the text.
    """
    refs: dict[str, set[str | None]] = {}
    for m in ACT_FIRST_RE.finditer(text):
        refs.setdefault(m.group(2).replace("-", "").upper(), set()).add(canonical_act(m.group(1)))
    for m in SEC_FIRST_RE.finditer(text):
        refs.setdefault(m.group(1).replace("-", "").upper(), set()).add(canonical_act(m.group(2)))
    out: list[tuple[str | None, str]] = []
    for num, acts in refs.items():
        named = sorted(a for a in acts if a)
        out += [(a, num) for a in named] or [(None, num)]
    return out


# --- Gold and raw files ---------------------------------------------------------------

def load_gold(limit: int | None = None) -> list[dict]:
    """Read gold_set.csv; gold_sections becomes a list. Keep the first `limit` rows if given."""
    with GOLD_CSV.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["gold_sections"] = [s for s in r["gold_section"].split(";") if s]
        r["abstain_expected"] = r["should_abstain"].strip().lower() == "yes"
    return rows[:limit] if limit else rows


def raw_path(mode: str) -> Path:
    """eval/results/raw_<mode>.jsonl"""
    return RESULTS_DIR / f"raw_{mode}.jsonl"


def read_raw(mode: str) -> dict[str, dict]:
    """Existing raw rows for a mode, keyed by question id ({} if none)."""
    path = raw_path(mode)
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def raw_record(qid: str, result: dict) -> dict:
    """The fields kept per question in raw_<mode>.jsonl."""
    return {"id": qid, "answer": result["answer"], "raw_answer": result.get("raw_answer", result["answer"]),
            "citations": [c["citation"] for c in result["citations"]],
            "retrieved": [r["chunk_id"] for r in result["retrieved"]],
            "abstained": result["abstained"], "confidence": result.get("confidence"),
            "latency_ms": result["latency_ms"]}


def run_mode(mode: str, gold: list[dict]) -> bool:
    """Ask every gold question not already in the raw file. False if the mode cannot run."""
    done = read_raw(mode)
    todo = [g for g in gold if g["id"] not in done]
    logger.info("%s: %d done, %d to run", mode, len(gold) - len(todo), len(todo))
    if not todo:
        return True
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = raw_path(mode)
    existed = path.exists()
    wrote = 0
    ok = True
    with path.open("a", encoding="utf-8") as fh:
        for i, g in enumerate(todo, start=1):
            try:
                result = ask(g["question"], mode=mode)
            except IndexNotBuiltError as err:
                logger.error("%s skipped: %s", mode, err)
                ok = False
                break
            if result.get("error"):
                logger.error("%s aborted: %s", mode, result["error"])
                ok = False
                break
            fh.write(json.dumps(raw_record(g["id"], result), ensure_ascii=False) + "\n")
            fh.flush()
            wrote += 1
            logger.info("  %s [%d/%d] %s  %d ms%s", mode, i, len(todo), g["id"], result["latency_ms"],
                        "  (abstained)" if result["abstained"] else "")
    if not ok and not existed and wrote == 0:
        path.unlink(missing_ok=True)
    return ok


# --- Metrics ------------------------------------------------------------------------------

def chunk_section(chunk_id: str) -> tuple[str, str]:
    """'BNS-103' -> ('BNS', '103'); 'BNS-2-p1' -> ('BNS', '2')."""
    act, section = chunk_id.split("-")[:2]
    return act, section


def gold_rank(gold: dict, retrieved: list[str]) -> int | None:
    """1-based rank of the first retrieved chunk from a gold section, or None."""
    for rank, cid in enumerate(retrieved, start=1):
        act, sec = chunk_section(cid)
        if act == gold["gold_act"] and sec in gold["gold_sections"]:
            return rank
    return None


def cites_gold(gold: dict, refs: list[tuple[str | None, str]]) -> bool:
    """True if any reference names a gold section (unqualified numbers count)."""
    return any(num in gold["gold_sections"] and act in (gold["gold_act"], None) for act, num in refs)


def is_stale(gold: dict, refs: list[tuple[str | None, str]]) -> bool:
    """Old-code number not taken from the question, or new-code citations with no gold among them."""
    asked_old = set(detect_old_reference(gold["question"]))
    if any(act in OLD_ACTS and (act, num) not in asked_old for act, num in refs):
        return True
    new_refs = [(act, num) for act, num in refs
                if act not in OLD_ACTS and not (act is None and (gold["gold_act"], num) in asked_old)]
    return bool(new_refs) and not cites_gold(gold, new_refs)


NA = float("nan")  # "not applicable": blank in the CSV, "-" in the printed table


def safe_ratio(num: float, den: float) -> float:
    """num / den, or NaN when den is 0."""
    return num / den if den else NA


def mode_metrics(mode: str, gold: list[dict], raw: dict[str, dict]) -> dict:
    """Compute one summary row for a mode from its raw outputs."""
    rows = [(g, raw[g["id"]]) for g in gold if g["id"] in raw]
    in_scope = [(g, r) for g, r in rows if not g["abstain_expected"]]
    metrics: dict = {"mode": mode, "n": len(rows)}

    if mode != "no_rag" and in_scope:
        ranks = [gold_rank(g, r["retrieved"]) for g, r in in_scope]
        metrics["hit@1"] = np.mean([rk == 1 for rk in ranks])
        metrics["hit@5"] = np.mean([rk is not None and rk <= 5 for rk in ranks])
        metrics["mrr"] = np.mean([1 / rk if rk else 0.0 for rk in ranks])
    else:
        metrics.update({"hit@1": NA, "hit@5": NA, "mrr": NA})

    refs = {g["id"]: extract_citations(r["raw_answer"]) for g, r in in_scope}
    metrics["citation_acc"] = safe_ratio(
        sum(not r["abstained"] and cites_gold(g, refs[g["id"]]) for g, r in in_scope), len(in_scope))
    answered = [(g, r) for g, r in in_scope if not r["abstained"]]
    metrics["stale_rate"] = safe_ratio(sum(is_stale(g, refs[g["id"]]) for g, _ in answered), len(answered))

    tp = sum(g["abstain_expected"] and r["abstained"] for g, r in rows)
    metrics["abstain_precision"] = safe_ratio(tp, sum(r["abstained"] for _, r in rows))
    metrics["abstain_recall"] = safe_ratio(tp, sum(g["abstain_expected"] for g, _ in rows))

    latencies = [r["latency_ms"] for _, r in rows]
    metrics["latency_median_ms"] = round(float(np.median(latencies))) if latencies else NA
    metrics["latency_p95_ms"] = round(float(np.percentile(latencies, 95))) if latencies else NA
    return metrics


def category_hit5(gold: list[dict], raw: dict[str, dict]) -> pd.DataFrame:
    """Hit@5 per category for in-scope questions."""
    records = [{"category": g["category"], "hit@5": (rk := gold_rank(g, raw[g["id"]]["retrieved"])) is not None
                and rk <= 5} for g in gold if g["id"] in raw and not g["abstain_expected"]]
    if not records:
        return pd.DataFrame(columns=["category", "n", "hit@5"])
    df = pd.DataFrame(records)
    return df.groupby("category").agg(n=("hit@5", "size"), **{"hit@5": ("hit@5", "mean")}).reset_index()


# --- Main ----------------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description="Evaluate BNS-Bench RAG modes on the gold set.")
    parser.add_argument("--limit", type=int, default=None, help="only the first N gold questions")
    parser.add_argument("--modes", nargs="+", default=ALL_MODES, choices=ALL_MODES)
    parser.add_argument("--fresh", action="store_true", help="delete existing raw files first")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the selected modes, then compute, save and print the summary."""
    args = parse_args(argv)
    gold = load_gold(args.limit)
    if args.fresh:
        for mode in args.modes:
            raw_path(mode).unlink(missing_ok=True)
    ran = [mode for mode in args.modes if run_mode(mode, gold)]
    skipped = [m for m in args.modes if m not in ran]

    summary = pd.DataFrame([mode_metrics(m, gold, read_raw(m)) for m in ran])
    if not summary.empty:
        summary.to_csv(SUMMARY_CSV, index=False)
        print(f"\nSummary over {len(gold)} gold questions ({SUMMARY_CSV}):")
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
    if skipped:
        print(f"\nSkipped (index not built): {', '.join(skipped)}")
    if "full" in ran:
        print("\nHit@5 per category (full mode):")
        print(category_hit5(gold, read_raw("full")).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    for noisy in ("httpx", "src.generate", "src.pipeline", "src.router", "src.retrieve", "src.index"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    sys.exit(main())
