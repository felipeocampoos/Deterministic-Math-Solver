"""Read-out for the external replication sets (CMedCalc-Bench, #220; MIMIC-IV, #223).

For every family with runs under output/experiments/<dataset>_<family>/<ARM>/... (written by
slurm/riskcalcs_pilot.slurm with DATASET=datasets/<dataset>), the paired Program-Solve minus
Open-book gap and the Blind minus Open-book gap with paper_paired_stats.paired_gap (ids resampled
with every seed of a case kept together, calculator-cluster bootstrap, sign-flip permutation p),
the same split by output type (decimal equation cases vs integer score cases, from the committed
dataset's `Output Type`), the Program-Solve no-value rate (tool_status != 'computed'), and the
MedCalc-Bench test-set gap of the same family alongside.

Rows of cases that are not in the committed dataset (a later rebuild) are not read out.

medcalc_diff_pp / medcalc_cluster95 are read from the tree `family_roots.arm_root` names (for gpt-oss-120b the
whole-note Open-book arm and the 8,192-program-token arms), normally output/experiments/medcalc_bench_decomp_ladder_<family>
in this tree and stay empty when that tree is absent (on exp/cmedcalc-bench: qwen72b, llama, medgemma4b
and medgemma27b, whose MedCalc-Bench runs are on #211, #212, #213 and #227).

  python analysis/external_dataset_gaps.py --dataset cmedcalc_numeric [--families qwen qwen32b ...]
      [--out output/experiments/cmedcalc_numeric/gaps.csv]
  python analysis/external_dataset_gaps.py --datasets mimic_calc mimic_calc_v2 --name mimic_calc_all

When `datasets/<dataset>/test.jsonl` is absent (redacted MIMIC builds), `output_type` is read from
the committed CSVs. Because HMAC-hashed ids reorder cases, `perm_p` in committed MIMIC `gaps.csv`
matches the unredacted cluster run while `diff_pp`, `cluster95`, accuracies and no-value rates match.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formulate_failure_buckets import ARM_METHODS, assert_arm_config  # noqa: E402
from family_roots import arm_root  # noqa: E402
from paper_paired_stats import as_frame, load, paired_gap  # noqa: E402

FAMILIES = ('qwen', 'qwen32b', 'qwencoder', 'mistral', 'phi35', 'llama', 'medgemma4b', 'qwen72b', 'medgemma27b', 'gptoss')
COLS = ('id', 'seed', 'is_correct', 'calculator_name', 'output_type', 'tool_status', 'run_id',
        'entity_mode', 'program_open_book', 'open_book', 'formula_present', 'suppress_formula')
GAP_KEYS = ('n_cases', 'n_seeds', 'n_calc', 'solver_acc', 'ref_acc', 'diff_pp', 'cluster95', 'perm_p')


def result_files(root, arm):
    m = ARM_METHODS[arm]
    ps = sorted(glob.glob(f'{root}/{arm}/test/*/*/{m}/*/all/results_*.csv'))
    return [p for p in ps if 'quarantine' not in p and not p.endswith('.pre_datefix_backup.csv')]


def dataset_rows(dataset):
    path = Path(f'datasets/{dataset}/test.jsonl')
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
    return {f"{r['Note ID']}:{r['Row Number']}": r['Output Type'] for r in rows}


def load_arm(root, arm, kinds):
    ps = result_files(root, arm)
    if not ps:
        return None
    df = pd.concat([pd.read_csv(p, usecols=lambda c: c in COLS) for p in ps])
    assert_arm_config(df, arm, source=f'{root}/{arm}')
    df = df.drop_duplicates(['seed', 'id'], keep='last')
    if kinds is not None:
        df = df[df.id.isin(kinds)].copy()
        df['kind'] = df.id.map(kinds)
    else:
        df = df.copy()
        df['kind'] = df['output_type']
    return df


def load_datasets_arm(datasets, fam, arm, kinds):
    parts = []
    for ds in datasets:
        ds_kinds = kinds.get(ds) if isinstance(kinds, dict) else None
        df = load_arm(f'output/experiments/{ds}_{fam}', arm, ds_kinds)
        if df is None:
            return None
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def gap_row(a, b, draws):
    g = paired_gap(as_frame(a), as_frame(b), draws=draws)
    return {k: g[k] for k in GAP_KEYS}


def compare(fam, solver, ref, dataset, kinds, draws, datasets=None):
    if datasets:
        a = load_datasets_arm(datasets, fam, solver, kinds)
        b = load_datasets_arm(datasets, fam, ref, kinds)
    else:
        root = f'output/experiments/{dataset}_{fam}'
        a, b = load_arm(root, solver, kinds), load_arm(root, ref, kinds)
    if a is None or b is None:
        return None
    row = dict(family=fam, dataset=dataset, solver=solver, reference=ref, **gap_row(a, b, draws))
    if 'tool_status' in a.columns:
        row['solver_no_value_rate'] = round(100 * (a.tool_status != 'computed').mean(), 2)
    kind_vals = (sorted(set(kinds.values())) if kinds is not None and not datasets
                 else sorted(set(a['kind'].dropna()) & set(b['kind'].dropna())))
    for kind in kind_vals:
        ak, bk = a[a.kind == kind], b[b.kind == kind]
        if len(ak) and len(bk) and ak.calculator_name.nunique() > 1:
            g = gap_row(ak, bk, draws)
            row.update({f'{kind}_n_cases': g['n_cases'], f'{kind}_diff_pp': g['diff_pp'], f'{kind}_cluster95': g['cluster95']})
    try:
        t = paired_gap(as_frame(load(arm_root(fam, solver), solver, 'all')),
                       as_frame(load(arm_root(fam, ref), ref, 'all')), draws=draws)
        row.update(medcalc_diff_pp=t['diff_pp'], medcalc_cluster95=t['cluster95'])
    except (ValueError, AssertionError):
        pass
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cmedcalc_numeric')
    ap.add_argument('--datasets', nargs='+', default=None)
    ap.add_argument('--name', default=None)
    ap.add_argument('--families', nargs='*', default=list(FAMILIES))
    ap.add_argument('--out', default=None)
    ap.add_argument('--draws', type=int, default=10000)
    a = ap.parse_args()
    label = (a.name or '_'.join(a.datasets)) if a.datasets else a.dataset
    out = Path(a.out or f'output/experiments/{label}/gaps.csv')
    out.parent.mkdir(parents=True, exist_ok=True)
    kinds = {d: dataset_rows(d) for d in a.datasets} if a.datasets else dataset_rows(a.dataset)
    rows, missing = [], []
    for fam in a.families:
        for solver, ref in (('E4', 'A3'), ('E1', 'A3')):
            r = compare(fam, solver, ref, label, kinds, a.draws, datasets=a.datasets)
            (rows if r else missing).append(r or f'{fam} {solver}-{ref}')
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df.to_string(index=False) if len(df) else f'no {label} runs yet')
    if missing:
        print('not yet run:', ', '.join(missing))


if __name__ == '__main__':
    main()
