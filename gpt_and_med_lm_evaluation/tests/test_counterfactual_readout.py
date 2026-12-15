"""Synthetic checks for analysis/counterfactual_readout.py (no model output is read)."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import counterfactual_readout as cr  # noqa: E402

SUITE = ROOT / "datasets" / "medcalc_counterfactual_v130"


def _write(root, fam, variant, arm, rows):
    d = root / f"medcalc_counterfactual_v130_{fam}/{variant}/{arm}/test/p/f/m/x/all"
    d.mkdir(parents=True, exist_ok=True)
    for s, g in pd.DataFrame(rows).groupby("seed"):
        g.to_csv(d / f"results_20990101_000000_s{s}.csv", index=False)


def _fake(tmp_path, stale_ids):
    ed = pd.read_csv(SUITE / "edits.csv")
    ed = ed[ed.output_type == "decimal"].groupby("calculator_name").head(3).head(60)
    for fam in cr.FAMILIES:
        for arm in cr.ARMS:
            for variant in cr.VARIANTS:
                rows = []
                for r in ed.itertuples():
                    gold = float(r.old_gold if variant == "original" else r.new_gold)
                    lo, hi = sorted((gold * 0.95, gold * 1.05))
                    for s in (42, 43):
                        pred = gold
                        if variant == "edited" and fam == "qwen" and r.id in stale_ids:
                            pred = float(r.old_gold)
                        rows.append(dict(id=r.id, seed=s, calculator_name=r.calculator_name, output_type="decimal",
                                         raw_prediction=f"Answer: {pred}", is_correct=bool(lo <= pred <= hi),
                                         ground_truth_answer=gold, lower_limit=lo, upper_limit=hi))
                _write(tmp_path, fam, variant, arm, rows)
    return ed


def test_stale_flag_and_counts(tmp_path):
    ed0 = pd.read_csv(SUITE / "edits.csv")
    ed0 = ed0[ed0.output_type == "decimal"].groupby("calculator_name").head(3).head(60)
    stale = set(ed0.id[:10])
    ed = _fake(tmp_path, stale)
    res = cr.readout(tmp_path, SUITE, draws=200)
    sec = res["secondary"]
    assert sec["qwen/A3"]["stale_pairs"] == 20 and sec["qwen/A3"]["denom_pairs"] == 2 * len(ed)
    assert sec["qwen/A3"]["stale_cases"] == 10 and sec["qwen/A3"]["denom_cases"] == len(ed)
    assert sec["mistral/E4"]["stale_pairs"] == 0
    assert sec["mistral/E4"]["upper_method"] == "CP on distinct cases"
    # zero stale on 60 distinct cases: one-sided 98.75% CP bound is about 7%, so not below 5%
    assert not sec["mistral/E4"]["recomputes_from_supplied_inputs"]
    gaps = res["accuracy_drop_original_minus_edited"]
    assert gaps["mistral/A1"]["diff_pp"] == 0 and gaps["qwen/A3"]["diff_pp"] > 0
    assert all("perm_p_holm" in g for g in gaps.values())


def test_stale_difference_sign():
    rng = np.random.default_rng(1)
    def frame(rate):
        n = 400
        return pd.DataFrame(dict(id=[f"c{i}" for i in range(n)], seed=42, calculator=[f"k{i % 20}" for i in range(n)],
                                 orig_correct=True, stale=rng.random(n) < rate))
    d = cr.stale_difference(frame(0.6), frame(0.1), draws=500)
    assert d["diff_pp"] > 0 and d["verdict"].startswith("Qwen2.5")
    d = cr.stale_difference(frame(0.3), frame(0.3), draws=500)
    assert d["verdict"] == "no resolved difference in stale-answer rate"


def test_sensitivity_sets_shape():
    s = pd.read_csv(SUITE / "sensitivity_sets.csv"); ed = pd.read_csv(SUITE / "edits.csv")
    assert list(s.id) == list(ed.id)
    assert s.S1.sum() == 12 and s.S2.sum() == 40 and s.S3.sum() == 67
    assert (s.S1 <= s.S2).all()
    h = pd.read_csv(SUITE / "hand_check_50.csv")
    assert len(h) == 50 and h.id.isin(ed.id).all() and h.edited_mention_is_entity.all()


def test_same_family_readout_and_names(tmp_path):
    ed0 = pd.read_csv(SUITE / "edits.csv")
    ed0 = ed0[ed0.output_type == "decimal"].groupby("calculator_name").head(3).head(60)
    _fake(tmp_path, set(ed0.id[:10]))                      # qwen is stale on 10 cases, mistral on none
    for arm in cr.ARMS:                                    # qwen2: a copy of mistral's files (never stale)
        for variant in cr.VARIANTS:
            src = tmp_path / f"medcalc_counterfactual_v130_mistral/{variant}/{arm}"
            dst = tmp_path / f"medcalc_counterfactual_v130_qwen2/{variant}/{arm}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            __import__("shutil").copytree(src, dst)
    res = cr.same_family_readout(tmp_path, SUITE, draws=300)
    sf = res["same_family"]
    assert list(res)[:2] == ["coverage", "control_outside_window"]          # the control is listed first
    assert sf["qwen2"]["stale_pairs"] == 0 and sf["qwen"]["stale_pairs"] > 0
    assert sf["difference"]["diff_pp"] > 0 and "Qwen2" in sf["difference"]["verdict"] and "cluster_97.5" in sf["difference"]
    assert set(res["secondary"]) == {"qwen2/A3", "qwen2/E4"} and all("upper_98.75" in v for v in res["secondary"].values())
    assert all("perm_p_holm" in g for g in res["accuracy_drop_original_minus_edited"].values())
    d = cr.stale_difference(*(pd.DataFrame(dict(id=["a", "b"], seed=42, calculator=["k1", "k2"], orig_correct=True,
                                               stale=[True, False])) for _ in range(2)), draws=50)
    assert d["verdict"] == "no resolved difference in stale-answer rate" and "cluster_97.5" not in d
