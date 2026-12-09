"""Significance tests for BNS-Bench RAG results.

Uses the raw_<mode>.jsonl files written by eval/run_eval.py and the same
per-question definitions (in-scope questions only):
  citation correct  the model's own text names a gold section (abstained = wrong)
  hit@5             a gold section is in the top 5 retrieved chunks

1. Exact McNemar test (binomial on discordant pairs) on citation correctness
   for no_rag vs full and dense vs full, over questions answered by both modes.
2. 95% bootstrap confidence intervals (1,000 resamples, percentile method)
   for Hit@5 and citation accuracy per mode.

Notes are printed when n is too small for a difference to be significant.

Run from bns-bench-rag/:  python -m eval.stats
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from eval.run_eval import ALL_MODES, cites_gold, extract_citations, gold_rank, load_gold, read_raw
from src import config

logger = logging.getLogger(__name__)

PAIRS: list[tuple[str, str]] = [("no_rag", "full"), ("dense", "full")]
N_BOOT = 1000
SEED = 42
ALPHA = 0.05
STATS_CSV = config.STATS_CSV


def per_question(mode: str) -> pd.DataFrame:
    """One row per in-scope question for a mode: id, category, cite_ok, hit5 (NaN for no_rag)."""
    raw = read_raw(mode)
    rows = []
    for g in load_gold():
        r = raw.get(g["id"])
        if r is None or g["abstain_expected"]:
            continue
        cite_ok = (not r["abstained"]) and cites_gold(g, extract_citations(r["raw_answer"]))
        rank = gold_rank(g, r["retrieved"]) if mode != "no_rag" else None
        hit5 = np.nan if mode == "no_rag" else float(rank is not None and rank <= 5)
        rows.append({"id": g["id"], "category": g["category"], "cite_ok": float(cite_ok), "hit5": hit5})
    return pd.DataFrame(rows)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar on paired 0/1 outcomes: (only_a_right, only_b_right, two-sided p)."""
    only_a = int(np.sum((a == 1) & (b == 0)))
    only_b = int(np.sum((a == 0) & (b == 1)))
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(min(only_a, only_b), n, 0.5, alternative="two-sided").pvalue
    return only_a, only_b, float(p)


def min_possible_p(discordant: int) -> float:
    """Smallest two-sided p the exact test can give with this many discordant pairs."""
    return 1.0 if discordant == 0 else min(1.0, 2 * 0.5 ** discordant)


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """(mean, 2.5th, 97.5th percentile) of the mean over bootstrap resamples."""
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare_pair(name_a: str, name_b: str, data: dict[str, pd.DataFrame]) -> dict | None:
    """McNemar on citation correctness for one pair of modes; None if either is missing."""
    if name_a not in data or name_b not in data:
        return None
    merged = data[name_a].merge(data[name_b], on="id", suffixes=("_a", "_b"))
    only_a, only_b, p = mcnemar_exact(merged["cite_ok_a"].to_numpy(), merged["cite_ok_b"].to_numpy())
    return {"comparison": f"{name_a} vs {name_b}", "n": len(merged), "only_a_right": only_a,
            "only_b_right": only_b, "p_value": p, "min_possible_p": min_possible_p(only_a + only_b)}


def small_n_note(row: dict) -> str:
    """Explain when the sample cannot show a significant difference."""
    discordant = row["only_a_right"] + row["only_b_right"]
    if row["min_possible_p"] > ALPHA:
        return (f"only {discordant} discordant pairs: even a perfect split cannot reach p < {ALPHA}; "
                "more questions are needed")
    if discordant < 10:
        return f"only {discordant} discordant pairs: the test has little power, treat the result as indicative"
    return ""


def main() -> int:
    """Print McNemar results and bootstrap CIs; save them to stats.csv."""
    data = {m: per_question(m) for m in ALL_MODES if read_raw(m)}
    data = {m: df for m, df in data.items() if not df.empty}
    missing = [m for m in ALL_MODES if m not in data]
    if not data:
        print("No raw results found. Run `python -m eval.run_eval` first.")
        return 1

    print("McNemar's exact test on citation correctness (in-scope questions answered by both modes)")
    tests = []
    for a, b in PAIRS:
        row = compare_pair(a, b, data)
        if row is None:
            print(f"  {a} vs {b}: skipped, no results for {', '.join(m for m in (a, b) if m not in data)}")
            continue
        tests.append(row)
        verdict = "significant" if row["p_value"] < ALPHA else "not significant"
        print(f"  {row['comparison']}: n={row['n']}, only {a} right={row['only_a_right']}, "
              f"only {b} right={row['only_b_right']}, p={row['p_value']:.4f} ({verdict} at {ALPHA})")
        if note := small_n_note(row):
            print(f"    note: {note}")

    print(f"\n95% bootstrap confidence intervals ({N_BOOT} resamples, seed {SEED})")
    cis = []
    for mode, df in data.items():
        for metric, col in (("citation_acc", "cite_ok"), ("hit@5", "hit5")):
            mean, lo, hi = bootstrap_ci(df[col].to_numpy(dtype=float))
            if np.isnan(mean):
                continue
            cis.append({"mode": mode, "metric": metric, "n": int(df[col].notna().sum()),
                        "mean": mean, "ci_low": lo, "ci_high": hi})
            print(f"  {mode:<7} {metric:<13} {mean:.3f}  [{lo:.3f}, {hi:.3f}]  n={cis[-1]['n']}")
    if any(c["n"] < 30 for c in cis):
        print("  note: with fewer than 30 questions per mode the intervals are wide; "
              "overlapping intervals do not show a real difference")
    if missing:
        print(f"\nNo results yet for: {', '.join(missing)}")

    rows = [{"kind": "mcnemar", **t} for t in tests] + [{"kind": "bootstrap_ci", **c} for c in cis]
    pd.DataFrame(rows).to_csv(STATS_CSV, index=False)
    print(f"\nSaved {STATS_CSV}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    sys.exit(main())
