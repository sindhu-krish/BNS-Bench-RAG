"""Report figures for BNS-Bench RAG, saved to eval/results/.

  citation_accuracy_by_mode.png   citation accuracy per mode (from summary.csv)
  full_hit5_by_category.png       Hit@5 per question category, full mode

Run from bns-bench-rag/:  python -m eval.plots
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt
import pandas as pd

from eval.run_eval import ALL_MODES, SUMMARY_CSV, category_hit5, load_gold, read_raw
from src import config

logger = logging.getLogger(__name__)

CITATION_PNG = config.CITATION_PNG
CATEGORY_PNG = config.CATEGORY_PNG
BAR_COLOR = "#4C72B0"
plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12})


def bar_chart(labels: list[str], values: list[float], title: str, xlabel: str, ylabel: str,
              path: Path, counts: list[int] | None = None) -> None:
    """Save a simple 0-1 bar chart with the value printed on each bar."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, values, color=BAR_COLOR, width=0.6)
    for i, (bar, v) in enumerate(zip(bars, values)):
        text = f"{v:.2f}" + (f"\n(n={counts[i]})" if counts else "")
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, text, ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    logger.info("saved %s", path)


def plot_citation_accuracy() -> bool:
    """Citation accuracy by mode, in the order no_rag, dense, hybrid, full."""
    if not SUMMARY_CSV.exists():
        logger.warning("summary.csv missing; run `python -m eval.run_eval` first")
        return False
    summary = pd.read_csv(SUMMARY_CSV)
    summary = summary[summary["mode"].isin(ALL_MODES)].set_index("mode").reindex(
        [m for m in ALL_MODES if m in set(summary["mode"])])
    bar_chart(list(summary.index), list(summary["citation_acc"].fillna(0)),
              "Citation accuracy by mode", "Mode", "Citation accuracy (share of questions)", CITATION_PNG)
    return True


def plot_full_hit5_by_category() -> bool:
    """Hit@5 per category for full mode."""
    raw = read_raw("full")
    if not raw:
        logger.warning("no full-mode results; run `python -m eval.run_eval --modes full` first")
        return False
    df = category_hit5(load_gold(), raw)
    bar_chart(list(df["category"]), list(df["hit@5"].astype(float)), "Hit@5 by question category (full mode)",
              "Question category", "Hit@5 (share of questions)", CATEGORY_PNG, counts=list(df["n"]))
    return True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    made = [plot_citation_accuracy(), plot_full_hit5_by_category()]
    sys.exit(0 if any(made) else 1)
