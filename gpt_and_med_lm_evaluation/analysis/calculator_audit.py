"""Preliminary literature-based audit of the 55 MedCalc-Bench calculators, and the paper's headline
gaps recomputed on calculator subsets defined by the audit's concern type (exploratory).

analysis/calculator_audit.csv carries one concern_type per calculator: replaced_by_guideline,
jurisdiction_dependent, contested_coefficient, use_specific_caveat, newer_version_exists or
none_identified. Internally the script maps these to three groups: S = replaced_by_guideline,
A = none_identified, C = every other concern. The three subsets are "all" (A, C, S),
"not replaced" (everything except replaced_by_guideline) and "no issue identified" (A only).
Every gold answer in the benchmark is the calculator's own output, so a replaced formula scores
"correct" whenever reproduced faithfully; this script asks whether the paper's conclusions depend
on those cells.

Every interval comes from analysis/paper_paired_stats.paired_gap, the same routine and rng that
produce the full-set intervals of the paper's Table 2 and supplement S5; this script only
chooses which rows to hand it.

  python analysis/calculator_audit.py [out_dir]

writes calculator_audit_gaps.csv and calculator_audit_tiers.csv under out_dir
(default output/experiments/calculator_audit/).
"""
import csv, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import load, as_frame, gold_solve, covered_ids, paired_gap

ROOT = Path('output/experiments')
FAMS = {'qwen': 'medcalc_bench_decomp_ladder_qwen', 'qwen32b': 'medcalc_bench_decomp_ladder_qwen32b'}
PAIRS = [('E4', 'A3', 'Program-Solve - Open-book arithmetic, formula and gold variables'),
         ('E4', 'A4', 'Program-Solve - Gold-Solve library, gold variables'),
         ('E5', 'A4', 'Program-Solve + syntax - Gold-Solve library, gold variables'),
         ('E1', 'A5', 'Blind Program-Solve - Extract-Solve library, both extract')]
SUBSETS = [('all', 'ACS'), ('not replaced', 'AC'), ('no issue identified', 'A')]
# Calculators whose supplied formula text was another calculator's (the alias map in
# calculator_formulas.py); every arm that reads the supplied text saw the same error.
ALIASED = {'Delta Gap', 'Delta Ratio', 'Albumin Corrected Delta Gap', 'Albumin Corrected Delta Ratio'}
GROUP_OF = {'replaced_by_guideline': 'S', 'none_identified': 'A'}   # every other concern_type is C
GROUP_NAME = {'A': 'no issue identified', 'C': 'other concern', 'S': 'replaced by guideline'}


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'calculator_audit'); out.mkdir(parents=True, exist_ok=True)
    tiers = {r['calculator']: GROUP_OF.get(r['concern_type'], 'C') for r in csv.DictReader(open('analysis/calculator_audit.csv'))}
    cov = covered_ids()
    rows = []
    for fam in FAMS:
        root = ROOT / FAMS[fam]
        arms = {a: as_frame(load(root, a, 'all')) for a in ('A3', 'A5', 'E1', 'E4', 'E5')}
        # Gold-Solve is not a run: exact on covered ids, abstains elsewhere.
        arms['A4'] = gold_solve(arms['A3'], cov)
        for solver, ref, label in PAIRS:
            a, b = arms[solver], arms[ref]
            selections = [(name, a[a.calculator.map(tiers).isin(list(allowed))],
                           b[b.calculator.map(tiers).isin(list(allowed))]) for name, allowed in SUBSETS]
            for sub_name, sel_a, sel_b in selections:
                if sel_a.empty:
                    continue
                g = paired_gap(sel_a, sel_b)
                rows.append(dict(family=fam, solver=solver, reference=ref, comparison=label, subset=sub_name,
                                 n_calculators=g['n_calc'], n_case_seed=g['n_case_seed'],
                                 solver_acc=g['solver_acc'], ref_acc=g['ref_acc'], diff_pp=g['diff_pp'],
                                 cluster95=g['cluster95'], case95=g['case95'], perm_p=g['perm_p']))
    pd.DataFrame(rows).to_csv(out / 'calculator_audit_gaps.csv', index=False)
    # per-tier accuracy of the three arms the paper leads with
    trows = []
    for fam in FAMS:
        arms = {a: as_frame(load(ROOT / FAMS[fam], a, 'all')) for a in ('A3', 'E1', 'E4')}
        for tier in ('A', 'C', 'S'):
            rec = dict(family=fam, tier=tier, group=GROUP_NAME[tier])
            for a, d in arms.items():
                vals = d[d.calculator.map(tiers) == tier].correct.astype(float)
                rec[f'{a}_acc'] = round(100 * float(vals.mean()), 2); rec['n_case_seed'] = int(len(vals))
            rec['n_calculators'] = sum(1 for t in tiers.values() if t == tier)
            trows.append(rec)
    pd.DataFrame(trows).to_csv(out / 'calculator_audit_tiers.csv', index=False)
    for r in rows:
        print(f"{r['family']:8s} {r['solver']}-{r['reference']:3s} {r['subset']:14s} calcs={r['n_calculators']:2d} "
              f"{r['solver_acc']:6.2f} vs {r['ref_acc']:6.2f}  diff {r['diff_pp']:+6.2f}  {r['cluster95']}")
    print()
    for r in trows:
        print(r)


if __name__ == '__main__':
    main()
