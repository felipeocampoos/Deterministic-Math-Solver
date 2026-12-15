"""Test-B: a fixed, stratified sample of the MedCalc-Bench-Verified train split for an independent
replication of every headline (issue #32). Zero model calls.

The train split has 10,538 rows over the same 55 calculators as the test set, heavily unbalanced
(16 to 927 per calculator). Test-B takes 20 rows per calculator uniformly at random (seed 0, one
rng, calculators in sorted order) so it is balanced exactly like the test set, after excluding every
train row whose note also appears in the test split (256 note ids are shared, 628 train rows), so
Test-B and the test set are disjoint at the note level, not only at the (note, calculator) level.
FeverPAIN has 16 note-disjoint rows and contributes all of them, so Test-B has 1,096 cases.

The ids are committed (`datasets/testb/testb_ids.csv`); the runner's `--case-ids-file` keeps exactly
those rows of `--split train` and writes results to a `testb_ids_all` leaf, next to `all`, in each
arm's directory. The per-case CSV then pairs with the test-set CSVs through the same paired_gap. The
power analysis (PR #199) says this adds cases, not calculators, so Test-B is a replication at the
same MDE (about 10 pp), not the power fix; it answers the reviewer's question "does the headline
hold on cases nobody tuned on" and gives an out-of-sample calibration set for the router's agreement
threshold.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/testb_sample.py [--per-calculator 20] [--seed 0] [--out datasets/testb]
The train split is read through prepare_hf_medcalc_bench.load_hf_rows (pinned revision).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prepare_hf_medcalc_bench import DEFAULT_DATASET_ID, DEFAULT_DATASET_REVISION, convert_rows, load_hf_rows  # noqa: E402


def note_of(case_id):
    return str(case_id).rsplit(':', 1)[0]


def stratified_sample(train, test, per_calculator=20, seed=0):
    """Rows of `train` (id, calculator_name, note_type, ...) sampled per calculator, excluding rows
    whose note id appears in `test`. Returns (sample frame, report dict)."""
    train = train.copy(); train['note'] = train.id.map(note_of)
    shared = set(test.id.map(note_of))
    pool = train[~train.note.isin(shared)]
    rng = np.random.default_rng(seed)
    parts, short = [], {}
    for calc in sorted(pool.calculator_name.unique()):
        g = pool[pool.calculator_name == calc]
        k = min(per_calculator, len(g))
        if k < per_calculator:
            short[calc] = int(len(g))
        parts.append(g.iloc[np.sort(rng.choice(len(g), size=k, replace=False))])
    sample = pd.concat(parts)
    report = dict(train_rows=int(len(train)), test_rows=int(len(test)), shared_note_ids=int(len(shared & set(train.note))),
                  train_rows_on_shared_notes=int(train.note.isin(shared).sum()), pool_rows=int(len(pool)),
                  per_calculator=per_calculator, seed=seed, calculators=int(sample.calculator_name.nunique()), cases=int(len(sample)),
                  calculators_short_of_quota=short, pair_overlap_with_test=int(len(set(sample.id) & set(test.id))),
                  note_overlap_with_test=int(len(set(sample.note) & shared)),
                  note_type=sample.note_type.value_counts().to_dict() if 'note_type' in sample else {},
                  test_note_type=test.note_type.value_counts().to_dict() if 'note_type' in test else {},
                  dataset=DEFAULT_DATASET_ID, revision=DEFAULT_DATASET_REVISION)
    return sample, report


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--per-calculator', type=int, default=20); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='datasets/testb'); ap.add_argument('--train-csv'); ap.add_argument('--test-csv')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.train_csv and a.test_csv:
        train, test = pd.read_csv(a.train_csv, dtype=str), pd.read_csv(a.test_csv, dtype=str)
    else:
        train = pd.DataFrame(convert_rows(load_hf_rows(DEFAULT_DATASET_ID, 'train', revision=DEFAULT_DATASET_REVISION)))
        test = pd.DataFrame(convert_rows(load_hf_rows(DEFAULT_DATASET_ID, 'test', revision=DEFAULT_DATASET_REVISION)))
    sample, report = stratified_sample(train, test, a.per_calculator, a.seed)
    sample[['id', 'calculator_name', 'note_type', 'output_type']].to_csv(out / 'testb_ids.csv', index=False)
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
