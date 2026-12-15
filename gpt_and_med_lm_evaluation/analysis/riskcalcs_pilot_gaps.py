"""The M3 pilot read-out (issues #177, #178): paired gaps on the RiskCalcs worked-example cases and
the variance components the power curve assumed. Zero model calls.

For each family with pilot runs (output/experiments/<dataset>_<family>, written by
slurm/riskcalcs_pilot.slurm), compute E4 minus A3 and E1 minus A3 with `paper_paired_stats.paired_gap`
and, next to them, the same gaps on the MedCalc-Bench test set; then the calculator / case / seed
variance split of the E4 minus A3 difference. With one case per calculator the case term is not
identifiable (it is absorbed into the calculator term), so the row reports var_calc_plus_case and
var_seed, and the MDE80 that a 300-calculator design would have under the measured calculator
variance, to set against PR #199's projection from the 55 MedCalc-Bench calculators. When a dataset
has several cases per calculator (riskcalcs_synth_core150), the three-way split and the MDE80 of a
300-calculator x 3-case design are added.

Usage, from any directory (paths resolve against gpt_and_med_lm_evaluation/):
  python analysis/riskcalcs_pilot_gaps.py [--dataset riskcalcs_core150] [--out output/experiments/riskcalcs_pilot/pilot_gaps.csv]
      [--include-writer-json]   (synthetic set: by default the 13 notes that leak the writer's JSON are left out)
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formulate_failure_buckets import ARM_METHODS, assert_arm_config  # noqa: E402
from paper_paired_stats import _usecols, as_frame, load, paired_gap  # noqa: E402

FAMILIES = ('qwen', 'qwen32b', 'mistral', 'phi35', 'qwencoder')
EVAL_DIR = Path(__file__).resolve().parents[1]
DATASETS = EVAL_DIR / 'datasets'
EXPERIMENTS = EVAL_DIR / 'output' / 'experiments'
MEDCALC_ROOT = str(EXPERIMENTS / 'medcalc_bench_decomp_ladder_{fam}')
Z80 = 1.959964 + 0.841621


def pilot_files(root, arm, leaf='all'):
    m = ARM_METHODS[arm]
    # the same exclusions paper_paired_stats.result_files and results_glob.seed_files apply
    return [p for p in sorted(glob.glob(f'{root}/{arm}/test/*/*/{m}/*/{leaf}/results_*.csv')) if 'quarantine' not in p and '.pre_datefix_backup' not in p]


def writer_json_cases(dataset):
    """Cases whose note carries the writer's raw JSON reply (report.json variable_validation), which
    shows the evaluated model the parameter names; excluded from the default read-out (#204 review)."""
    path = DATASETS / dataset / 'report.json'
    if not path.exists():
        return set()
    return set(json.loads(path.read_text(encoding='utf-8')).get('variable_validation', {}).get('writer_json_cases', []))


def dataset_ids(dataset, include_writer_json=False):
    """Case ids of the committed dataset, so rows of cases dropped by a later rebuild (duplicates,
    leaks) are not read out; notes that leak the writer's JSON are left out unless asked for;
    None when the dataset directory is not here."""
    path = DATASETS / dataset / 'test.jsonl'
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
    ids = {f"{r['Note ID']}:{r['Row Number']}" for r in rows}
    return ids if include_writer_json else ids - writer_json_cases(dataset)


def load_pilot(root, arm, ids=None):
    ps = pilot_files(root, arm)
    if not ps:
        return None
    df = pd.concat([pd.read_csv(p, usecols=_usecols) for p in ps])
    assert_arm_config(df, arm, source=f'{root}/{arm} (pilot)')
    df = df.drop_duplicates(['seed', 'id'], keep='last')
    return df[df.id.isin(ids)] if ids is not None else df


def one_case_components(a, b):
    """Variance split of the per-(case, seed) difference when each calculator has one case: the
    calculator and case terms are confounded and reported together; the seed term is separate."""
    m = as_frame(a).merge(as_frame(b)[['id', 'seed', 'correct']], on=['id', 'seed'], suffixes=('_s', '_r'))
    m['d'] = m.correct_s.astype(bool).astype(int) - m.correct_r.astype(bool).astype(int)
    per_calc = m.groupby('calculator').d.mean()
    var_cc = float(per_calc.var(ddof=1))
    var_seed = float(m.groupby('calculator').d.var(ddof=1).mean()) if m.seed.nunique() > 1 else 0.0
    return dict(n_calc=int(per_calc.size), n_seeds=int(m.seed.nunique()), sd_calc_plus_case=round(var_cc ** 0.5, 3), sd_seed=round(var_seed ** 0.5, 3),
                mde80_pp_at_300_calcs_1_case=round(Z80 * 100 * np.sqrt(var_cc / 300 + var_seed / (300 * max(m.seed.nunique(), 1))), 2),
                mde80_pp_at_this_n=round(Z80 * 100 * np.sqrt(var_cc / per_calc.size + var_seed / (per_calc.size * max(m.seed.nunique(), 1))), 2))


def compare(fam, solver, ref, dataset, draws=10000, include_writer_json=False):
    root = str(EXPERIMENTS / f'{dataset}_{fam}'); ids = dataset_ids(dataset, include_writer_json)
    a, b = load_pilot(root, solver, ids), load_pilot(root, ref, ids)
    if a is None or b is None:
        return None
    g = paired_gap(as_frame(a), as_frame(b), draws=draws)
    row = dict(family=fam, dataset=dataset, solver=solver, reference=ref, **{k: g[k] for k in ('n_cases', 'n_seeds', 'n_calc', 'solver_acc', 'ref_acc', 'diff_pp', 'cluster95', 'perm_p')})
    row['excluded_writer_json_cases'] = 0 if include_writer_json else len(writer_json_cases(dataset))
    row.update(one_case_components(a, b))
    if g['n_cases'] > g['n_calc']:
        # several cases per calculator (the synthetic set): the case term is identifiable, so report
        # paired_gap's three-way split next to the confounded one-case figures.
        row.update(sd_calc=g['sd_calc'], sd_case=g['sd_case'], sd_seed=g['sd_seed'], icc=g['icc'],
                   mde80_pp_at_300_calcs_3_cases=round(Z80 * 100 * np.sqrt(g['sd_calc'] ** 2 / 300 + g['sd_case'] ** 2 / 900 + g['sd_seed'] ** 2 / (900 * g['n_seeds'])), 2))
    try:
        t = paired_gap(as_frame(load(MEDCALC_ROOT.format(fam=fam), solver, 'all')), as_frame(load(MEDCALC_ROOT.format(fam=fam), ref, 'all')), draws=draws)
        row.update(medcalc_diff_pp=t['diff_pp'], medcalc_cluster95=t['cluster95'], medcalc_sd_calc=t.get('sd_calc'))
    except (ValueError, AssertionError):
        pass
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', default='riskcalcs_core150')
    ap.add_argument('--out', default=str(EXPERIMENTS / 'riskcalcs_pilot' / 'pilot_gaps.csv')); ap.add_argument('--draws', type=int, default=10000)
    ap.add_argument('--include-writer-json', action='store_true', help='keep the notes that leak the writer JSON (sensitivity only)')
    a = ap.parse_args(); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rows, missing = [], []
    for fam in FAMILIES:
        for solver, ref in (('E4', 'A3'), ('E1', 'A3')):
            r = compare(fam, solver, ref, a.dataset, a.draws, a.include_writer_json)
            (rows if r else missing).append(r or f'{fam} {solver}-{ref}')
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    print(df.to_string(index=False) if len(df) else f'no {a.dataset} runs yet')
    if missing:
        print('not yet run:', ', '.join(missing))


if __name__ == '__main__':
    main()
