"""Note budget and variable access, each held fixed in turn (the A4b runs).

The archived Note only arm (decomposition ladder A1) runs one_shot_cot with
entity_mode=none and, at the commit it ran on, a hard-coded
min(max_case_words, 120) case cap: it reads 120 words and no gold variables.
The length-matched runs under medcalc_bench_lenmatch_{fam}/ (one_shot_cot and
zero_shot_cot at 250 words) were launched with entity_mode=gold, so the 120
against 250 comparison in analysis/note_budget_lenmatch.py changes note length
and variable access at the same time. The A4b runs under
medcalc_bench_lenmatch_entitynone_{fam}/ are one_shot_cot at 250 words with
entity_mode=none, which lets each factor move alone:

  gold250_minus_none250   variable access, budget fixed at 250 words
  none250_minus_none120   note length, no gold variables in either arm
  a3_minus_none250        Open-book arithmetic (whole note, gold variables,
                          formula text) against the 250-word note-only arm;
                          budget, variable access and template all differ,
                          so nothing is held fixed in this row

Every interval is analysis/paper_paired_stats.paired_gap, the routine and rng
behind every paired interval in the paper: case bootstrap, calculator-cluster
bootstrap, 10,000 draws, seed 0. Five seeds 42 to 46, the full 1,100 cases.

Writes output/experiments/note_budget/entity_none.csv (the gaps) and
output/experiments/note_budget/entity_none_arms.csv (per-family mean accuracy
and seed sd of the five arms). Zero model calls.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/note_budget_entity_none.py [out_dir]
"""
import glob, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import paired_gap, as_frame, holm

FAMILIES = ['qwen', 'qwen32b', 'mistral', 'phi35']
COLS = ['id', 'seed', 'is_correct', 'calculator_name']

# arm key: (glob pattern, note budget in words (0 = whole note), entity_mode, method)
# The A3 manifests of all four families record max_case_words = 0, so Open-book reads the whole note.
ARMS = {
    'none120': ('output/experiments/medcalc_bench_decomp_ladder_{fam}/A1/test/*/*/one_shot_cot/*/all/results_*.csv', 120, 'none', 'one_shot_cot'),
    'gold250': ('output/experiments/medcalc_bench_lenmatch_{fam}/test/*/*/one_shot_cot/*/all/results_*.csv', 250, 'gold', 'one_shot_cot'),
    'none250': ('output/experiments/medcalc_bench_lenmatch_entitynone_{fam}/test/*/*/one_shot_cot/*/all/results_*.csv', 250, 'none', 'one_shot_cot'),
    'zs250': ('output/experiments/medcalc_bench_lenmatch_{fam}/test/*/*/zero_shot_cot/*/all/results_*.csv', 250, 'gold', 'zero_shot_cot'),
    'a3': ('output/experiments/medcalc_bench_decomp_ladder_{fam}/A3/test/*/*/medcalc_open_book/*/all/results_*.csv', 0, 'gold', 'medcalc_open_book'),
}

# (name, a, b): the gap is a minus b.
GAPS = [('gold250_minus_none250', 'gold250', 'none250'),
        ('none250_minus_none120', 'none250', 'none120'),
        ('a3_minus_none250', 'a3', 'none250')]


def load(fam, arm):
    pat = ARMS[arm][0].format(fam=fam)
    ps = [p for p in sorted(glob.glob(pat)) if 'quarantine' not in p and not p.endswith('.pre_datefix_backup.csv')]
    if not ps:
        return None
    d = pd.concat([pd.read_csv(p, usecols=COLS) for p in ps]).drop_duplicates(['seed', 'id'], keep='last')
    d['is_correct'] = d.is_correct.astype(bool)
    return d


def arm_row(fam, arm, d):
    per = d.groupby('seed').is_correct.mean() * 100
    _, budget, em, method = ARMS[arm]
    return dict(family=fam, arm=arm, method=method, note_words=budget, entity_mode=em,
                seeds=int(d.seed.nunique()), n=int(d.id.nunique()),
                mean=round(float(per.mean()), 2), sd=round(float(per.std(ddof=1)), 2) if len(per) > 1 else float('nan'))


def main(out_dir='output/experiments/note_budget'):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gaps, arms = [], []
    for fam in FAMILIES:
        frames = {arm: load(fam, arm) for arm in ARMS}
        for arm, d in frames.items():
            if d is not None:
                arms.append(arm_row(fam, arm, d))
        for name, a, b in GAPS:
            if frames[a] is None or frames[b] is None:
                continue
            g = paired_gap(as_frame(frames[a]), as_frame(frames[b]))
            seeds = sorted(set(frames[a].seed) & set(frames[b].seed))
            gaps.append(dict(family=fam, comparison=name, n=g['n_cases'], seeds='-'.join(str(s) for s in (seeds[0], seeds[-1])) if seeds else '',
                             acc_a=g['solver_acc'], acc_b=g['ref_acc'], diff_pp=g['diff_pp'],
                             case95=g['case95'], cluster95=g['cluster95'], perm_p=g['perm_p']))
    if not gaps:
        raise SystemExit('no entity-none runs on disk')
    gdf = pd.DataFrame(gaps)
    for fam, grp in gdf.groupby('family', sort=False):
        gdf.loc[grp.index, 'holm_p'] = holm(grp.perm_p.values)
    adf = pd.DataFrame(arms)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(adf.to_string(index=False)); print(); print(gdf.to_string(index=False))
    gdf.to_csv(out_dir / 'entity_none.csv', index=False)
    adf.to_csv(out_dir / 'entity_none_arms.csv', index=False)
    print('wrote', out_dir / 'entity_none.csv', 'and', out_dir / 'entity_none_arms.csv')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/note_budget')
