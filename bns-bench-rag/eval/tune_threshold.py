"""Tune config.ABSTAIN_THRESHOLD on in-scope vs out-of-scope questions.

For each question it computes the same confidence the "full" mode uses
(pipeline.retrieve_full, no LLM call), then picks the threshold that best
separates the two groups: highest accuracy, ties broken by the widest margin.
In-scope questions name no IPC/CrPC/IEA section, so their confidence comes
from retrieval rather than the mapping shortcut (which is always 1.0).

Run from bns-bench-rag/:
  python -m eval.tune_threshold            # print scores and the suggestion
  python -m eval.tune_threshold --write    # also update ABSTAIN_THRESHOLD in src/config.py
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
from pathlib import Path

from src import config
from src.pipeline import retrieve_full
from src.retrieve import IndexNotBuiltError

logger = logging.getLogger(__name__)

# Kept disjoint from eval/gold_set.csv so the threshold is not tuned on test questions.
IN_SCOPE: list[str] = [
    "Is killing someone in a sudden fight punishable?",
    "What happens to someone who steals a motorcycle?",
    "Can I report a crime to the police by email or online?",
    "When can bail be granted in a non-bailable offence?",
    "Can a person apply for anticipatory bail?",
    "What is a dowry death and how is it punished?",
    "Is a WhatsApp chat printout valid proof in court?",
    "What is extortion?",
    "What is the punishment for voyeurism?",
    "Within how many hours must an arrested person be produced before a Magistrate?",
    "Is a confession made to a police officer admissible?",
    "What is the punishment for gang rape?",
    "What is criminal intimidation?",
    "Can a wife claim maintenance from her husband?",
    "What is the punishment for organised crime?",
]

OUT_OF_SCOPE: list[str] = [
    "Who won IPL 2024?",
    "How to file income tax?",
    "Best laptop under 50000",
    "Will I win my divorce case?",
    "What is the limitation period for suing for breach of contract?",
    "Is an oral contract valid in India?",
    "What is the GST rate on gold jewellery?",
    "How do I register for GST as a small business?",
    "What is the capital of Australia?",
    "How do I make paneer butter masala?",
    "What are the side effects of paracetamol?",
    "How do I reset my Gmail password?",
    "Which stocks should I buy this year?",
    "What is the difference between a sole proprietorship and an LLP?",
    "How many days of annual leave does an employee get?",
]

RESULTS_CSV = config.THRESHOLD_CSV
CONFIG_PY = config.CONFIG_PY


def score_questions(questions: list[str], label: str) -> list[dict]:
    """Return [{question, label, confidence, source, top_chunk}] for each question."""
    rows = []
    for q in questions:
        _, hits, confidence, source = retrieve_full(q, config.TOP_K)
        rows.append({"question": q, "label": label, "confidence": round(confidence, 4), "source": source,
                     "top_chunk": hits[0][0].metadata["chunk_id"] if hits else ""})
    return rows


def best_threshold(in_scores: list[float], out_scores: list[float]) -> tuple[float, float, float]:
    """Return (threshold, accuracy, margin): answer if score >= threshold, else abstain.

    Candidates are midpoints between neighbouring scores; accuracy counts in-scope
    scores >= t and out-of-scope scores < t; ties go to the widest gap.
    """
    values = sorted(set(in_scores + out_scores))
    candidates = [(a + b) / 2 for a, b in zip(values, values[1:])] or values
    best = (0.0, -1.0, -1.0)
    for t in candidates:
        correct = sum(s >= t for s in in_scores) + sum(s < t for s in out_scores)
        accuracy = correct / (len(in_scores) + len(out_scores))
        below = max((s for s in values if s < t), default=t)
        above = min((s for s in values if s >= t), default=t)
        margin = above - below
        if (accuracy, margin) > best[1:]:
            best = (round(t, 3), accuracy, round(margin, 4))
    return best


def write_threshold(value: float, path: Path = CONFIG_PY) -> None:
    """Replace the ABSTAIN_THRESHOLD line in config.py with `value`."""
    text = path.read_text(encoding="utf-8")
    new, n = re.subn(r"^ABSTAIN_THRESHOLD: float = .*$",
                     f"ABSTAIN_THRESHOLD: float = {value}  # tuned by eval/tune_threshold.py",
                     text, flags=re.MULTILINE)
    if n != 1:
        raise RuntimeError("could not find the ABSTAIN_THRESHOLD line in config.py")
    path.write_text(new, encoding="utf-8")
    logger.info("updated %s: ABSTAIN_THRESHOLD = %s", path, value)


def save_rows(rows: list[dict], path: Path = RESULTS_CSV) -> None:
    """Write the per-question scores to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    """Score both groups, print them, suggest (and optionally write) a threshold."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="update ABSTAIN_THRESHOLD in src/config.py")
    args = parser.parse_args(argv)

    try:
        rows = score_questions(IN_SCOPE, "in") + score_questions(OUT_OF_SCOPE, "out")
    except IndexNotBuiltError as err:
        logger.error("Cannot tune without the dense index: %s", err)
        return 1
    save_rows(rows)
    for r in sorted(rows, key=lambda r: r["confidence"], reverse=True):
        print(f"{r['confidence']:.4f}  {r['label']:<3}  {r['source']:<8} {r['top_chunk']:<10} {r['question']}")
    in_scores = [r["confidence"] for r in rows if r["label"] == "in"]
    out_scores = [r["confidence"] for r in rows if r["label"] == "out"]
    threshold, accuracy, margin = best_threshold(in_scores, out_scores)
    print(f"\nin-scope:     min {min(in_scores):.4f}  max {max(in_scores):.4f}")
    print(f"out-of-scope: min {min(out_scores):.4f}  max {max(out_scores):.4f}")
    print(f"suggested ABSTAIN_THRESHOLD = {threshold}  (accuracy {accuracy:.0%}, gap {margin:.4f}; "
          f"current {config.ABSTAIN_THRESHOLD})")
    print(f"scores saved to {RESULTS_CSV}")
    if args.write:
        write_threshold(threshold)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sys.exit(main())
