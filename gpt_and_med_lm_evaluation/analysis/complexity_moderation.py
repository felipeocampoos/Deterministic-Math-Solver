"""Does the Program-Solve advantage over Open-book arithmetic grow with arithmetic complexity?

The mechanism hypothesis behind the paper's executor interface is that a program helps most where
the arithmetic is hard (many operations, branching) and not at all where the formula is one or two
operations. This script recomputes the paper's E4 - A3 paired gap (Program-Solve minus Open-book
arithmetic, formula and gold variables given) separately for the low, medium and high complexity
strata of temporal/calculator_complexity_tags.csv, and prints whether the gap is monotone in
complexity and whether the low stratum is consistent with zero.

Every interval comes from analysis/paper_paired_stats.paired_gap, the same routine and rng that
produce the full-set intervals of the paper's Table 2 and supplement S5; this script only chooses
which rows to hand it, the way analysis/calculator_audit.py does for the audit subsets.

  python analysis/complexity_moderation.py [out_dir]

writes complexity_gap.csv under out_dir (default output/experiments/complexity_moderation/).
Run from gpt_and_med_lm_evaluation/.
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import load, as_frame, paired_gap

ROOT = Path('output/experiments')
TAGS = Path('../temporal/calculator_complexity_tags.csv')
FAMS = ['qwen', 'qwen32b', 'mistral', 'phi35', 'qwencoder', 'medgemma27b']
SOLVER, REF = 'E4', 'A3'
ORDER = ['low', 'medium', 'high']
# 'all' hands paired_gap the unrestricted frames, so its row reproduces the headline gap exactly.
TIERS = [('all', set(ORDER))] + [(t, {t}) for t in ORDER]


def select_tier(frame, stratum, allowed):
    """Rows of a paired_gap frame whose calculator is tagged with one of `allowed`.

    `stratum` maps calculator name to its complexity_stratum. A calculator missing from the map
    maps to NaN, so it falls out of every single-tier subset instead of being guessed into one."""
    return frame[frame.calculator.map(stratum).isin(list(allowed))]


def monotone(gaps):
    """True when the gap does not decrease from low to medium to high."""
    return all(a <= b for a, b in zip(gaps, gaps[1:]))


def crosses_zero(interval):
    """A paired_gap interval is formatted '[lo, hi]'; True when it contains 0."""
    lo, hi = (float(x) for x in interval.strip('[]').split(','))
    return lo <= 0 <= hi


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'complexity_moderation')
    out.mkdir(parents=True, exist_ok=True)
    tags = pd.read_csv(TAGS)
    stratum = dict(zip(tags.calculator_name, tags.complexity_stratum))
    n_calc = tags.complexity_stratum.value_counts().to_dict()
    rows = []
    for fam in FAMS:
        root = ROOT / f'medcalc_bench_decomp_ladder_{fam}'
        a, b = (as_frame(load(root, arm, 'all')) for arm in (SOLVER, REF))
        for name, allowed in TIERS:
            sel_a, sel_b = select_tier(a, stratum, allowed), select_tier(b, stratum, allowed)
            if sel_a.empty:
                continue
            g = paired_gap(sel_a, sel_b)
            rows.append(dict(family=fam, solver=SOLVER, reference=REF, tier=name,
                             n_calculators=g['n_calc'], n_case_seed=g['n_case_seed'],
                             solver_acc=g['solver_acc'], ref_acc=g['ref_acc'], diff_pp=g['diff_pp'],
                             cluster95=g['cluster95'], case95=g['case95'], perm_p=g['perm_p'],
                             icc=g['icc'], n_eff=g['n_eff']))
    df = pd.DataFrame(rows)
    df.to_csv(out / 'complexity_gap.csv', index=False)
    print(f'calculators per stratum: {n_calc}')
    for fam in FAMS:
        d = df[df.family == fam].set_index('tier')
        for t in ['all'] + ORDER:
            if t in d.index:
                r = d.loc[t]
                print(f"{fam:8s} {t:7s} calcs={int(r.n_calculators):2d} {r.solver_acc:6.2f} vs {r.ref_acc:6.2f}  "
                      f"diff {r.diff_pp:+6.2f}  {r.cluster95}")
        if all(t in d.index for t in ORDER):
            gaps = [float(d.loc[t].diff_pp) for t in ORDER]
            print(f"  -> {fam}: gaps low/medium/high = {gaps}  monotone={monotone(gaps)}  "
                  f"low crosses zero={crosses_zero(d.loc['low'].cluster95)}\n")


if __name__ == '__main__':
    main()
