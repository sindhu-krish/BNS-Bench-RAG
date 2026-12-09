"""Offline tests for eval/faithfulness.py helpers, eval/stats.py and eval/plots.py.

No Ollama or index needed: the LLM judge itself is checked with
`python -m eval.faithfulness --check`.

Run:  pytest tests/test_eval_layer.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eval import plots
from eval.faithfulness import aggregate, cohen_kappa, split_claims
from eval.stats import bootstrap_ci, mcnemar_exact, min_possible_p, small_n_note


def test_split_claims_keeps_abbreviations_and_drops_fragments() -> None:
    """'Rs. 5000' stays in one claim; list markers, headings and tiny fragments go."""
    answer = ("**Punishment:**\n- Murder is punished with a fine of Rs. 5000 under Sec. 103.\n"
              "2. The offender may also be imprisoned for life. Fine.")
    assert split_claims(answer) == ["Murder is punished with a fine of Rs. 5000 under Sec. 103.",
                                    "The offender may also be imprisoned for life."]


@pytest.mark.parametrize("votes, score", [([True, True], 1.0), ([True, False], 0.5), ([False], 0.0)])
def test_aggregate(votes: list[bool], score: float) -> None:
    """All supported 1, some 0.5, none 0."""
    assert aggregate(votes) == score


def test_cohen_kappa() -> None:
    """Perfect agreement gives 1; agreement at chance level gives 0."""
    assert cohen_kappa([1, 0, 0.5, 1], [1, 0, 0.5, 1]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)


def test_mcnemar_counts_discordant_pairs() -> None:
    """Only pairs where the modes disagree count; 0 vs 10 discordant is significant."""
    a = np.array([0] * 10 + [1] * 5)
    b = np.array([1] * 10 + [1] * 5)
    only_a, only_b, p = mcnemar_exact(a, b)
    assert (only_a, only_b) == (0, 10)
    assert p == pytest.approx(2 * 0.5 ** 10)
    assert mcnemar_exact(a, a) == (0, 0, 1.0)


def test_small_n_note() -> None:
    """With 4 discordant pairs even a 0-4 split cannot reach p < 0.05."""
    assert min_possible_p(4) == 0.125
    row = {"only_a_right": 0, "only_b_right": 4, "min_possible_p": min_possible_p(4)}
    assert "cannot reach" in small_n_note(row)
    big = {"only_a_right": 2, "only_b_right": 20, "min_possible_p": min_possible_p(22)}
    assert small_n_note(big) == ""


def test_bootstrap_ci_brackets_the_mean() -> None:
    """The interval contains the mean, is reproducible, and ignores NaN."""
    values = np.array([1.0] * 30 + [0.0] * 20 + [np.nan] * 5)
    mean, lo, hi = bootstrap_ci(values)
    assert mean == pytest.approx(0.6)
    assert lo < mean < hi
    assert bootstrap_ci(values) == (mean, lo, hi)


def test_plots_write_pngs(tmp_path, monkeypatch) -> None:
    """Both charts are saved when results exist."""
    summary = tmp_path / "summary.csv"
    pd.DataFrame({"mode": ["no_rag", "full"], "citation_acc": [0.0, 0.7]}).to_csv(summary, index=False)
    monkeypatch.setattr(plots, "SUMMARY_CSV", summary)
    monkeypatch.setattr(plots, "CITATION_PNG", tmp_path / "cit.png")
    monkeypatch.setattr(plots, "CATEGORY_PNG", tmp_path / "cat.png")
    monkeypatch.setattr(plots, "read_raw", lambda mode: {"L01": {"retrieved": ["BNS-103"]},
                                                         "C01": {"retrieved": ["BNS-1"]}})
    assert plots.plot_citation_accuracy() and plots.plot_full_hit5_by_category()
    assert (tmp_path / "cit.png").stat().st_size > 0 and (tmp_path / "cat.png").stat().st_size > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
