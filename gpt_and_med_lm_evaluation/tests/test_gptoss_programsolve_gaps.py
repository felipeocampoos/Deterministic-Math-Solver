"""Tests for analysis/gptoss_programsolve_gaps.py (#56): the arm checks that read the CSV's own columns, the
separation of the two ladder open-book runs, and the sign and matched flag of the paired contrasts."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
for p in (MODULE_DIR, MODULE_DIR / "analysis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gptoss_programsolve_gaps as g  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)


def _results(correct_rate: float, entity_mode: str, seed: int, n_calc=6, n_ids=8, blank=False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_calc):
        for i in range(n_ids):
            rows.append(dict(id=f"{c}:{i}", seed=seed, is_correct=bool(rng.random() < correct_rate),
                             calculator_name=f"calc{c}", category="other", raw_prediction="" if blank else "x",
                             entity_mode=entity_mode))
    return pd.DataFrame(rows)


def _write_arm(root: Path, arm: str, rate: float, entity_mode: str, n_files: int = 5) -> None:
    d = root / arm / "test" / "p" / "free_text" / "m" / "model" / "all"
    d.mkdir(parents=True)
    for k, seed in enumerate(SEEDS[:n_files]):
        _results(rate, entity_mode, seed).to_csv(d / f"results_2026110{k}_000000_s{seed}.csv", index=False)


def test_ladder_arm_needs_five_files(tmp_path, monkeypatch):
    _write_arm(tmp_path, "E4", 0.9, "gold", n_files=4)
    with pytest.raises(FileNotFoundError):
        g.ladder_arm("E4", tmp_path)


def test_ladder_arm_rejects_a_mislabelled_entity_mode(tmp_path):
    _write_arm(tmp_path, "A3", 0.9, "none")           # an A3 must be gold
    with pytest.raises(ValueError, match="entity_mode"):
        g.ladder_arm("A3", tmp_path)


def test_ladder_arm_reads_the_requested_root_only(tmp_path):
    full, w250 = tmp_path / "full", tmp_path / "w250"
    _write_arm(full, "A3", 0.95, "gold")
    _write_arm(w250, "A3", 0.5, "gold")
    assert g.ladder_arm("A3", full).is_correct.mean() > g.ladder_arm("A3", w250).is_correct.mean() + 0.2
    assert len(g.ladder_arm("A3", full)) == 5 * 6 * 8


def test_compute_signs_and_matched_flags():
    arms = {"E4": _results(0.9, "gold", 42), "E1": _results(0.5, "none", 42), "A3full": _results(0.97, "gold", 42),
            "A3w250": _results(0.8, "gold", 42), "A3flat": _results(0.8, "gold", 42), "OS": _results(0.78, "gold", 42)}
    acc, gaps = g.compute(arms, draws=50)
    by = gaps.set_index("contrast")
    assert by.loc["E4 - A3full", "diff_pp"] < 0 < by.loc["E4 - A3w250", "diff_pp"]
    assert by.loc["E1 - E4", "diff_pp"] < 0
    assert bool(by.loc["E4 - A3full", "matched"]) and not bool(by.loc["E4 - A3flat", "matched"])
    assert set(acc.arm) == set(arms)
    # a pair with a pre-audit open-book run (3 Sep A3, 9 Aug flat) on exactly one side crosses the formula catalogue
    flagged = set(gaps.loc[gaps.cross_catalogue, "contrast"])
    assert flagged == {"E4 - A3w250", "E1 - A3w250", "A3full - A3w250", "E4 - A3flat", "E1 - A3flat"}


def test_blank_rate_counts_empty_and_missing():
    d = pd.DataFrame(dict(raw_prediction=["a", "", None, "  "]))
    assert g.blank_rate(d) == pytest.approx(0.75)
