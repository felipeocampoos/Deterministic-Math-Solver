"""Synthetic checks for analysis/placebo_samestack_check.py (no model output is read)."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import placebo_samestack_check as ps  # noqa: E402


def _arm(rate_by_calc, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for c, rate in enumerate(rate_by_calc):
        for i in range(20):
            for s in (42, 43, 44, 45, 46):
                rows.append(dict(id=f"c{c}-{i}", seed=s, calculator_name=f"calc{c}", is_correct=bool(rng.random() < rate)))
    return pd.DataFrame(rows)


def test_collapse_and_no_drift():
    k = 30
    same = {"correct": _arm([0.8] * k, 1), "no_formula": _arm([0.3] * k, 2), "sibling_wrong": _arm([0.3] * k, 3)}
    rows = {r["contrast"]: r for r in ps.analyse("qwen", same, same)}
    assert rows["correct - no_formula"]["excludes_zero"] and rows["correct - no_formula"]["diff_pp"] > 40
    assert not rows["sibling_wrong - no_formula"]["excludes_zero"]
    assert rows["R(sibling_wrong)"]["verdict"] == "collapses"
    for arm in ps.ARMS:
        d = rows[f"{arm}: same-stack - committed"]
        assert d["diff_pp"] == 0 and not d["excludes_zero"]


def test_drift_detected():
    k = 30
    same = {"correct": _arm([0.8] * k, 1), "no_formula": _arm([0.3] * k, 2), "sibling_wrong": _arm([0.3] * k, 3)}
    committed = dict(same, no_formula=_arm([0.5] * k, 4))
    rows = {r["contrast"]: r for r in ps.analyse("mistral", same, committed)}
    assert rows["no_formula: same-stack - committed"]["excludes_zero"] and rows["no_formula: same-stack - committed"]["diff_pp"] < -10
