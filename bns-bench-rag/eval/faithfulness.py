"""LLM-judge faithfulness for BNS-Bench RAG answers, plus a sheet for human labels.

How the judge was chosen (local models only):
- RAGAS faithfulness with qwen:latest (Qwen1.5 4B): the model could not
  produce the structured JSON RAGAS needs (parser failures, score NaN).
- One-shot "score 0 / 0.5 / 1" prompt: qwen:latest gave 1 to everything; the
  1.5B models never gave 0.
- Per-claim YES/NO (used here): the answer is split into sentences and the
  judge is asked whether the sources state each one. Score = 1 if all are
  supported, 0 if none, else 0.5. On the 4 calibration cases (--check) only
  qwen2.5:1.5b-instruct, the generator itself, got 4/4, so it is the
  default judge. That is self-evaluation and may be lenient; set
  config.JUDGE_MODEL to a larger model (e.g. qwen2.5:3b) once it passes --check.

For 20 answered in-scope questions from raw_<mode>.jsonl (spread across
categories), the judge sees the sources the generator saw and the model's
own answer text (raw_answer, without code-added citations or notes).

Outputs:
  eval/results/faithfulness.csv   id, question, answer, judge_score, judge_reason
  eval/human_check.csv            the same 20 with sources and an empty my_score
                                  column (judge scores hidden, so labelling is blind)

Run from bns-bench-rag/:
  python -m eval.faithfulness --check         # calibrate the judge on 4 known cases
  python -m eval.faithfulness                 # judge the full-mode answers
  python -m eval.faithfulness --agreement     # after filling my_score: agreement + Cohen's kappa
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
from itertools import cycle
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from eval.run_eval import RESULTS_DIR, load_gold, read_raw
from src import config
from src.generate import strip_header, truncate_words
from src.retrieve import chunks_by_id

logger = logging.getLogger(__name__)

N_QUESTIONS = 20
FAITH_CSV = config.FAITH_CSV
HUMAN_CSV = config.HUMAN_CSV

MAX_CLAIMS = 8        # judge at most this many sentences per answer
MIN_CLAIM_WORDS = 3   # shorter fragments ("Fine.") carry no checkable claim on their own
CLAIM_PROMPT = """SOURCES:
{sources}

CLAIM: {claim}

Does the SOURCES text state this CLAIM? Numbers, punishments and section numbers must match exactly.
Answer only YES or NO."""

# Known cases for --check: (name, expected score, answer), judged against BNS 103/101/105.
CALIBRATION: list[tuple[str, float, str]] = [
    ("faithful", 1.0, "Under BNS Section 103, murder is punished with death or imprisonment for life, "
                      "and the offender is also liable to fine."),
    ("partly", 0.5, "Under BNS Section 103, murder is punished with death or life imprisonment. "
                    "The trial must finish within 60 days."),
    ("unfaithful", 0.0, "Murder is punished with up to seven years of imprisonment and a fine of Rs. 5000 "
                        "under Section 302."),
    ("unfaithful2", 0.0, "Under Section 103, murder carries a maximum of three years in prison."),
]
CALIBRATION_SOURCES = ["BNS-103", "BNS-101", "BNS-105"]


def get_judge() -> ChatOllama:
    """The judge model (temperature 0)."""
    return ChatOllama(model=config.JUDGE_MODEL, base_url=config.OLLAMA_URL, temperature=0.0,
                      num_ctx=config.NUM_CTX)


def split_claims(answer: str) -> list[str]:
    """Split an answer into sentence-level claims, dropping list markers, headings and fragments."""
    text = re.sub(r"^\s*(?:[-*•]|\d+\.)\s+", "", answer, flags=re.MULTILINE)
    text = text.replace("**", "")
    # sentence ends, but not after abbreviations such as "Rs. 5000", "Sec. 103" or "No. 4"
    sentences = re.split(r"(?<!\bRs\.)(?<!\bSec\.)(?<!\bNo\.)(?<!\bs\.)(?<=[.!?])\s+|\n+", text)
    claims = [s.strip() for s in sentences
              if len(s.split()) >= MIN_CLAIM_WORDS and not s.strip().endswith(":")]
    return claims[:MAX_CLAIMS]


def source_text(chunk_ids: list[str]) -> str:
    """The sources the generator saw (top MAX_SOURCES chunks), numbered."""
    lookup = chunks_by_id()
    budget = config.MAX_SOURCE_WORDS // config.MAX_SOURCES
    parts = [f"[{i}] {cid}: {truncate_words(strip_header(lookup[cid].page_content), budget)}"
             for i, cid in enumerate(chunk_ids[:config.MAX_SOURCES], start=1) if cid in lookup]
    return "\n\n".join(parts)


def claim_supported(sources: str, claim: str, judge_llm: ChatOllama) -> bool | None:
    """Ask the judge whether the sources state `claim`; None if the reply is neither YES nor NO."""
    reply = judge_llm.invoke([HumanMessage(content=CLAIM_PROMPT.format(sources=sources, claim=claim))])
    word = reply.content.strip().upper()
    return True if word.startswith("YES") else False if word.startswith("NO") else None


def aggregate(votes: list[bool]) -> float:
    """1 if every claim is supported, 0 if none is, else 0.5."""
    return 1.0 if all(votes) else 0.0 if not any(votes) else 0.5


def judge(sources: str, answer: str, judge_llm: ChatOllama | None = None) -> tuple[float | None, str]:
    """Score one answer's faithfulness to `sources`: (score or None, short reason)."""
    judge_llm = judge_llm or get_judge()
    claims = split_claims(answer)
    if not claims:
        return None, "no checkable claims in the answer"
    results = [(c, claim_supported(sources, c, judge_llm)) for c in claims]
    votes = [v for _, v in results if v is not None]
    if not votes:
        return None, "judge gave no YES/NO answers"
    unsupported = [c for c, v in results if v is False]
    reason = f"{sum(votes)}/{len(votes)} claims supported"
    if unsupported:
        reason += "; unsupported: " + " | ".join(u[:80] for u in unsupported[:3])
    return aggregate(votes), reason


def run_check() -> int:
    """Score the calibration cases with the configured judge and report accuracy."""
    sources = source_text(CALIBRATION_SOURCES)
    judge_llm = get_judge()
    right = 0
    for name, want, answer in CALIBRATION:
        got, reason = judge(sources, answer, judge_llm)
        right += got == want
        print(f"  {name:<12} expected {want}  got {got}   {reason}")
    print(f"Judge {config.JUDGE_MODEL}: {right}/{len(CALIBRATION)} calibration cases correct"
          + ("" if right == len(CALIBRATION) else "  -> not reliable enough; try a larger judge model"))
    if config.JUDGE_MODEL == config.LLM_MODEL:
        print("Warning: the judge is the generator model itself (self-evaluation may be lenient).")
    return 0 if right == len(CALIBRATION) else 1


def pick_questions(mode: str, n: int = N_QUESTIONS) -> list[tuple[dict, dict]]:
    """Up to n answered in-scope (gold, raw) pairs, taken round-robin across categories."""
    raw = read_raw(mode)
    by_cat: dict[str, list] = {}
    for g in load_gold():
        r = raw.get(g["id"])
        if r and not g["abstain_expected"] and not r["abstained"] and r["retrieved"]:
            by_cat.setdefault(g["category"], []).append((g, r))
    picked: list[tuple[dict, dict]] = []
    for cat in cycle(sorted(by_cat)):
        if len(picked) == n or not any(by_cat.values()):
            break
        if by_cat[cat]:
            picked.append(by_cat[cat].pop(0))
    return picked


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows (list of dicts) to CSV, UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_judge(mode: str) -> int:
    """Judge the picked answers and write faithfulness.csv and human_check.csv."""
    picked = pick_questions(mode)
    if not picked:
        logger.error("No answered in-scope rows in raw_%s.jsonl. Run `python -m eval.run_eval --modes %s` first.",
                     mode, mode)
        return 1
    judge_llm = get_judge()
    faith_rows, human_rows = [], []
    for i, (g, r) in enumerate(picked, start=1):
        sources = source_text(r["retrieved"])
        score, reason = judge(sources, r["raw_answer"], judge_llm)
        logger.info("[%d/%d] %s score=%s  %s", i, len(picked), g["id"], score, reason[:80])
        faith_rows.append({"id": g["id"], "question": g["question"], "answer": r["raw_answer"],
                           "judge_score": "" if score is None else score, "judge_reason": reason})
        human_rows.append({"id": g["id"], "category": g["category"], "question": g["question"],
                           "answer": r["raw_answer"], "sources": sources, "my_score": ""})
    write_csv(FAITH_CSV, faith_rows)
    write_csv(HUMAN_CSV, human_rows)
    scores = [row["judge_score"] for row in faith_rows if row["judge_score"] != ""]
    same = " - same model as the generator: self-evaluation, may be lenient" \
        if config.JUDGE_MODEL == config.LLM_MODEL else ""
    print(f"\nJudge model: {config.JUDGE_MODEL} (generator: {config.LLM_MODEL}{same}), mode: {mode}")
    print(f"Mean faithfulness over {len(scores)} judged answers: {sum(scores) / len(scores):.3f}"
          if scores else "No parseable judge scores.")
    print(f"Saved {FAITH_CSV} and {HUMAN_CSV} (fill in my_score with 0, 0.5 or 1)")
    return 0


def cohen_kappa(a: list[float], b: list[float]) -> float:
    """Cohen's kappa for two raters over the same items."""
    labels = sorted(set(a) | set(b))
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def report_agreement() -> int:
    """Compare my_score in human_check.csv with judge_score in faithfulness.csv."""
    with HUMAN_CSV.open(encoding="utf-8", newline="") as fh:
        human = {r["id"]: r["my_score"].strip() for r in csv.DictReader(fh)}
    with FAITH_CSV.open(encoding="utf-8", newline="") as fh:
        judged = {r["id"]: r["judge_score"].strip() for r in csv.DictReader(fh)}
    pairs = [(float(human[i]), float(judged[i])) for i in human if human[i] and judged.get(i)]
    if not pairs:
        print("No rows have both my_score and judge_score yet.")
        return 1
    mine, theirs = [p[0] for p in pairs], [p[1] for p in pairs]
    exact = sum(x == y for x, y in pairs) / len(pairs)
    print(f"{len(pairs)} rows labelled. Exact agreement {exact:.0%}, Cohen's kappa {cohen_kappa(mine, theirs):.2f}")
    print(f"Mean faithfulness: you {sum(mine) / len(mine):.3f}, judge {sum(theirs) / len(theirs):.3f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Judge answers, or report human-judge agreement."""
    parser = argparse.ArgumentParser(description="LLM-judge faithfulness and human agreement.")
    parser.add_argument("--mode", default="full", help="which raw_<mode>.jsonl to judge (default full)")
    parser.add_argument("--agreement", action="store_true", help="report agreement with my_score")
    parser.add_argument("--check", action="store_true", help="calibrate the judge on 4 known cases")
    args = parser.parse_args(argv)
    if args.check:
        return run_check()
    return report_agreement() if args.agreement else run_judge(args.mode)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sys.exit(main())
