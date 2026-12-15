"""Tests for analysis/placebo_analysis.py (#42): verdict rules, recovery fraction, calculator-level sign flip and the
assembled read-out on a synthetic set where the answer is known by construction."""
import numpy as np
import pandas as pd
import pytest

import analysis.placebo_analysis as m


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(m, "DRAWS", 400)


def test_verdict_rules():
    assert m.verdict(0.05, -0.2, 0.3) == "collapses"             # upper bound below 0.5 and point <= 0.25
    assert m.verdict(0.95, 0.85, 1.02) == "retained"             # lower bound above 0.5 and point >= 0.75
    assert m.verdict(0.74, 0.52, 1.03) == "intermediate or unresolved"   # point below 0.75
    assert m.verdict(0.3, -0.1, 0.8) == "intermediate or unresolved"     # interval straddles 0.5


def test_ratio_boot_ends_and_midpoint():
    rng = np.random.default_rng(0)
    c = rng.uniform(60, 90, 40)
    n = c - rng.uniform(20, 40, 40)
    r_none, ci_none, den = m.ratio_boot(c, n.copy(), n, np.random.default_rng(1))
    r_full, ci_full, _ = m.ratio_boot(c, c.copy(), n, np.random.default_rng(1))
    r_half, _, _ = m.ratio_boot(c, (c + n) / 2, n, np.random.default_rng(1))
    assert r_none == pytest.approx(0.0) and r_full == pytest.approx(1.0) and r_half == pytest.approx(0.5)
    assert ci_none[0] <= 0.0 <= ci_none[1] and den[0] > 0


def test_signflip_p_is_calculator_level():
    big = np.full(30, 20.0)
    assert m.signflip_p(big, np.random.default_rng(0)) < 0.01
    sym = np.tile([5.0, -5.0], 15)                               # mean exactly zero
    assert m.signflip_p(sym, np.random.default_rng(0)) > 0.9


def _arm(acc_by_calc, shift=0, seeds=(42, 43, 44, 45, 46), n=20):
    rng = np.random.default_rng(1000 + shift)                      # 10% of answers flip at random: real variance
    rows = []
    for c, acc in acc_by_calc.items():
        for i in range(n):
            base = (i / n) < acc
            for s in seeds:
                ok = base != (rng.random() < 0.1)
                rows.append(dict(id=f"{c}:{i}", seed=s, is_correct=bool(ok), calculator_name=c,
                                 raw_prediction="1.0"))
    return pd.DataFrame(rows)


def test_analyse_known_answer():
    calcs = {f"c{j}": 0.7 + 0.02 * j for j in range(12)}
    low = {k: 0.1 + 0.02 * j for j, k in enumerate(calcs)}
    arms = {"correct": _arm(calcs), "no_formula": _arm(low, 1), "sibling_wrong": _arm(low, 2),
            "unrelated_fluent": _arm(low, 3), "name_obfuscated": _arm(calcs, 4), "shuffled_tokens": _arm(low, 5)}
    out = m.analyse("toy", arms)
    rec = {r["arm"]: r for r in out["recovery"]}
    assert rec["sibling_wrong"]["verdict"] == "collapses" and rec["name_obfuscated"]["verdict"] == "retained"
    contrasts = {r["contrast"]: r for r in out["contrasts"]}
    assert contrasts["sibling_wrong - correct"]["diff_pp"] == pytest.approx(-48.0, abs=6)
    assert abs(contrasts["sibling_wrong - no_formula"]["diff_pp"]) < 8
    assert len(out["contrasts"]) == 8 and all(0 <= r["holm_p"] <= 1 for r in out["contrasts"])
    t = out["tost"][0]
    assert t["diff_pp"] == pytest.approx(48.0, abs=6) and t["verdict_stated"].startswith("not equivalent")


def test_no_ratio_when_formula_gain_not_resolved():
    # correct and no_formula drawn with the same accuracy and different random flips (rng seeds 1002 and 1003, chosen so the
    # calculator-cluster interval of their difference straddles 0); the placebo arms are other draws of the same thing
    same = {f"c{j}": 0.4 + 0.03 * j for j in range(12)}
    arms = {"correct": _arm(same, 2), "no_formula": _arm(same, 3)}
    arms.update({k: _arm(same, 10 + i) for i, k in enumerate(("sibling_wrong", "unrelated_fluent", "name_obfuscated",
                                                              "shuffled_tokens"))})
    rec = m.analyse("toy", arms)["recovery"]
    assert all(r["verdict"].startswith("not reported") for r in rec)


def test_ranked_breaks_ties_by_name_whatever_the_input_order():
    delta = pd.Series({"Wells": 32.5, "FeverPAIN": 32.5, "Zeta": 40.0, "Alpha": 10.0, "Beta": 32.5 + 1e-12})
    expect = ["Zeta", "Beta", "FeverPAIN", "Wells", "Alpha"]      # 1e-12 is float noise, so Beta ties with the others
    assert m.ranked(delta) == ["Zeta", "Beta", "FeverPAIN", "Wells", "Alpha"] == expect
    assert m.ranked(delta.iloc[::-1]) == expect
    assert m.ranked(delta.sample(frac=1, random_state=3)) == expect
