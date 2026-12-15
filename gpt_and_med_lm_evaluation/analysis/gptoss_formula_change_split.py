"""A3full - A3w250 split by whether the calculator's formula text changed between the pre-audit catalogue
(commit 76b63d7, which the 3 Sep ladder run used) and the audited one now (#234, #241, review by sebasmos).

    python analysis/gptoss_formula_change_split.py [out_dir]

Writes `formula_change_by_calculator.csv` (one row per calculator: both texts' hashes and whether they differ) and
`a3full_vs_a3w250_by_formula_change.csv` (the contrast on the unchanged and on the changed calculators)."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gptoss_programsolve_gaps as g  # noqa: E402
from paper_paired_stats import as_frame, paired_gap  # noqa: E402

OLD_COMMIT = "76b63d7"
FORMULAS = "gpt_and_med_lm_evaluation/calculator_formulas.py"
REPO = Path(__file__).resolve().parents[2]


def load_catalogue(source: str, name: str):
    os.environ.pop("EXTRA_CALCULATOR_FORMULAS_PATH", None)  # the guard of #242: only the committed catalogue counts
    ns = {"__file__": str(REPO / FORMULAS), "__name__": name}
    exec(compile(source, name, "exec"), ns)
    return ns["get_formula"]


def formula_hashes(names) -> pd.DataFrame:
    old_src = subprocess.run(["git", "show", f"{OLD_COMMIT}:{FORMULAS}"], cwd=REPO, check=True,
                             capture_output=True, text=True).stdout
    old_get = load_catalogue(old_src, "catalogue_old")
    new_get = load_catalogue((REPO / FORMULAS).read_text(), "catalogue_new")
    h = lambda t: hashlib.sha256(t.encode()).hexdigest()[:12]  # noqa: E731
    rows = [dict(calculator_name=n, old_text_sha=h(old_get(n)), new_text_sha=h(new_get(n))) for n in sorted(names)]
    out = pd.DataFrame(rows)
    out["formula_changed"] = out.old_text_sha != out.new_text_sha
    return out


def main(argv=None) -> int:
    out_dir = Path((argv or sys.argv[1:] or ["output/experiments/gptoss_programsolve"])[0])
    full, w250 = g.ladder_arm("A3", g.LADDER_FULLNOTE), g.ladder_arm("A3")
    per_calc = formula_hashes(set(w250.calculator_name))
    rows = []
    for label, flag in (("unchanged", False), ("changed", True)):
        names = set(per_calc[per_calc.formula_changed == flag].calculator_name)
        r = paired_gap(as_frame(full[full.calculator_name.isin(names)]), as_frame(w250[w250.calculator_name.isin(names)]),
                       draws=10000, seed=0)
        rows.append(dict(formula_text=label, n_calc=r["n_calc"], n_cases=r["n_cases"], a3full_acc_pp=r["solver_acc"],
                         a3w250_acc_pp=r["ref_acc"], diff_pp=r["diff_pp"], cluster95_pp=r["cluster95"], perm_p=r["perm_p"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    per_calc.to_csv(out_dir / "formula_change_by_calculator.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "a3full_vs_a3w250_by_formula_change.csv", index=False, float_format="%.6g")
    print(per_calc.formula_changed.value_counts().to_string())
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
