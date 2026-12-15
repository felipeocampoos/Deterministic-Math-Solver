"""Same-stack check of the placebo read-out (#42, #243), as task/PLACEBO_SAMESTACK_CHECK.md fixes it.

  python analysis/placebo_samestack_check.py [--samestack-root DIR] [--committed-root DIR] [--ladder-root DIR] [--out CSV]

Run from gpt_and_med_lm_evaluation/. Zero model calls. Reads `no_formula`, `correct` and `sibling_wrong`
(five seeds, both 7B models) run on one server per model, and reuses analysis/placebo_analysis.py for the
loaders, the recovery fraction and its verdict, and paper_paired_stats.paired_gap for the contrasts:

  1. same-stack contrasts: sibling_wrong - no_formula, correct - no_formula, correct - sibling_wrong;
  2. R for sibling_wrong with the preregistered verdict;
  3. drift: each same-stack arm minus the committed run of that arm, paired on (id, seed).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placebo_analysis as pa  # noqa: E402
from paper_paired_stats import as_frame, paired_gap  # noqa: E402

ARMS = ("no_formula", "correct", "sibling_wrong")
CONTRASTS = (("sibling_wrong", "no_formula"), ("correct", "no_formula"), ("correct", "sibling_wrong"))


def load_arms(root: Path, baseline: Path, model: str) -> dict[str, pd.DataFrame]:
    return {"no_formula": pa.load_no_formula(baseline, model),
            "correct": pa.load_placebo(root, "correct", model),
            "sibling_wrong": pa.load_placebo(root, "sibling_wrong", model)}


def gap_row(kind: str, model: str, label: str, a: pd.DataFrame, b: pd.DataFrame) -> dict:
    m = as_frame(a).merge(as_frame(b)[["id", "seed", "correct"]], on=["id", "seed"], suffixes=("_a", "_b"))
    if (m.correct_a == m.correct_b).all():  # identical outcomes: paired_gap divides by a zero variance
        acc = round(100 * float(m.correct_a.mean()), 2)
        return dict(kind=kind, model=model, contrast=label, n_cases=int(m.id.nunique()), n_seeds=int(m.seed.nunique()),
                    a_acc_pp=acc, b_acc_pp=acc, diff_pp=0.0, cluster95_pp="[0.00, 0.00]", case95_pp="[0.00, 0.00]",
                    excludes_zero=False, R="", R_ci95="", verdict="")
    g = paired_gap(as_frame(a), as_frame(b), draws=pa.DRAWS, seed=0)
    lo, hi = (float(x) for x in g["cluster95"].strip("[]").split(","))
    return dict(kind=kind, model=model, contrast=label, n_cases=g["n_cases"], n_seeds=g["n_seeds"], a_acc_pp=g["solver_acc"],
                b_acc_pp=g["ref_acc"], diff_pp=g["diff_pp"], cluster95_pp=g["cluster95"], case95_pp=g["case95"],
                excludes_zero=bool(lo > 0 or hi < 0), R="", R_ci95="", verdict="")


def analyse(model: str, same: dict[str, pd.DataFrame], committed: dict[str, pd.DataFrame]) -> list[dict]:
    rows = [gap_row("same-stack", model, f"{a} - {b}", same[a], same[b]) for a, b in CONTRASTS]
    c, s, n = (pa.calc_means(same[k]) for k in ("correct", "sibling_wrong", "no_formula"))
    s, n = s.reindex(c.index), n.reindex(c.index)
    r, rci, den = pa.ratio_boot(c.to_numpy(), s.to_numpy(), n.to_numpy(), np.random.default_rng(0))
    gain = den[0] > 0
    rows.append(dict(kind="same-stack", model=model, contrast="R(sibling_wrong)", n_cases=len(same["correct"].id.unique()),
                     n_seeds=5, a_acc_pp=round(float(s.mean()), 2), b_acc_pp=round(float(n.mean()), 2), diff_pp="",
                     cluster95_pp="", case95_pp="", excludes_zero="", R=round(r, 3), R_ci95=pa.fmt(rci),
                     verdict=pa.verdict(r, *rci) if gain else "not reported (correct - no_formula includes 0)"))
    rows += [gap_row("drift", model, f"{k}: same-stack - committed", same[k], committed[k]) for k in ARMS]
    return rows


def main(argv=None) -> int:
    exp = Path("output/experiments")
    ap = argparse.ArgumentParser()
    ap.add_argument("--samestack-root", type=Path, default=exp / "medcalc_placebo_samestack")
    ap.add_argument("--committed-root", type=Path, default=exp / "medcalc_placebo")
    ap.add_argument("--ladder-root", type=Path, default=exp)
    ap.add_argument("--out", type=Path, default=exp / "medcalc_placebo_samestack" / "samestack_check.csv")
    a = ap.parse_args(argv)
    rows = []
    for model in pa.MODELS:
        same = load_arms(a.samestack_root, a.samestack_root / "baseline", model)
        committed = load_arms(a.committed_root, a.ladder_root, model)
        rows += analyse(model, same, committed)
    df = pd.DataFrame(rows); a.out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(a.out, index=False)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
