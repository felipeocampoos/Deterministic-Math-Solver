"""Test-B against the test set (issue #32): the same paired gaps, side by side. Zero model calls.

For each family with Test-B runs (split `train`, leaf `testb_ids_all`, written by slurm/testb.slurm),
compute E4 minus A3 and E1 minus A3 with `paper_paired_stats.paired_gap` on Test-B, and next to it the
same gap on the test set (leaf `all`), so the replication question is one row: do the intervals
overlap and does the sign hold. A family without Test-B runs is listed, not failed. The test-set
arms are read from `family_roots.arm_root` (gpt-oss-120b keeps its matched-budget arms in separate trees).

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/testb_gaps.py [--out output/experiments/testb/testb_gaps.csv]
"""
import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formulate_failure_buckets import ARM_METHODS, assert_arm_config  # noqa: E402
from family_roots import arm_root  # noqa: E402
from paper_paired_stats import _usecols, as_frame, load, paired_gap  # noqa: E402

FAMILIES = ('qwen', 'qwen32b', 'mistral', 'phi35', 'qwencoder', 'qwen72b', 'llama', 'medgemma4b', 'medgemma27b', 'gptoss')
ROOT = 'output/experiments/medcalc_bench_decomp_ladder_{fam}'
COMPARISONS = (('E4', 'A3'), ('E1', 'A3'))


def testb_files(root, arm, leaf='testb_ids_all'):
    m = ARM_METHODS[arm]
    ps = sorted(glob.glob(f'{root}/{arm}/train/*/*/{m}/*/{leaf}/results_*.csv'))
    return [p for p in ps if 'quarantine' not in p]


def load_testb(root, arm):
    ps = testb_files(root, arm)
    if not ps:
        return None
    df = pd.concat([pd.read_csv(p, usecols=_usecols) for p in ps])
    assert_arm_config(df, arm, source=f'{root}/{arm} (Test-B)')
    return df.drop_duplicates(['seed', 'id'], keep='last')


def compare(fam, solver, ref, draws=10000):
    root = ROOT.format(fam=fam)
    a, b = load_testb(root, solver), load_testb(root, ref)
    if a is None or b is None:
        return None
    g = paired_gap(as_frame(a), as_frame(b), draws=draws)
    row = dict(family=fam, solver=solver, reference=ref, set='Test-B', **{k: g[k] for k in ('n_cases', 'n_seeds', 'n_calc', 'solver_acc', 'ref_acc', 'diff_pp', 'cluster95', 'perm_p', 'icc', 'mde80_cluster')})
    try:
        t = paired_gap(as_frame(load(arm_root(fam, solver), solver, 'all')), as_frame(load(arm_root(fam, ref), ref, 'all')), draws=draws)
        row.update(test_solver_acc=t['solver_acc'], test_ref_acc=t['ref_acc'], test_diff_pp=t['diff_pp'], test_cluster95=t['cluster95'],
                   same_sign=(t['diff_pp'] > 0) == (g['diff_pp'] > 0))
    except (ValueError, AssertionError):
        pass
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='output/experiments/testb/testb_gaps.csv'); ap.add_argument('--draws', type=int, default=10000)
    a = ap.parse_args(); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rows, missing = [], []
    for fam in FAMILIES:
        for solver, ref in COMPARISONS:
            r = compare(fam, solver, ref, a.draws)
            (rows if r else missing).append(r or f'{fam} {solver}-{ref}')
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    print(df.to_string(index=False) if len(df) else 'no Test-B runs yet')
    if missing:
        print('not yet run:', ', '.join(missing))


if __name__ == '__main__':
    main()
