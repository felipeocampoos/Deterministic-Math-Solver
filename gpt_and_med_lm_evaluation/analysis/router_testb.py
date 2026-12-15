"""The three-way router on Test-B: a held-out check of rules that were fixed on the test set (#179).

`analysis/router_three_way.py` chose its tiers and its agreement rule while looking at the 1,100 test
cases. This script applies the same code path, unchanged (`agree`, `assemble`, the tiers, the operating
points and the 5 percent band are imported, not copied), to Test-B: 1,096 train-split cases on notes
that share no note with the test set (`datasets/testb/`), with Program-Solve (E4) and Open-book
arithmetic (A3) runs for five seeds per checkpoint. Nothing is tuned here. No model calls, no cluster.

Two differences from the test-set script, both forced by what exists on Test-B:

  * Library tier. On the test set the library on gold variables is exact by audit, so T0 is correct by
    construction. No such audit existed for Test-B, so this script runs the library on the Test-B gold
    variables (`tool_calculators.compute_tool_answer`, the call `analysis/audit_variable_matching.py`
    makes) and scores it with the benchmark scorer. T0 is the set of rows where the library returns a
    value; its correctness is measured, and a row where the library raises falls through to the
    program tiers. The audit is written to router_testb_library_audit.csv.
  * Extract variant only where Extract-Solve ran on Test-B. For a checkpoint with A5 Test-B runs (same
    leaf convention as E4 and A3: `{arm}/train/.../testb_ids_all/`) the script also reports the
    `extract` variant, built by `router_three_way.assemble` exactly as on the test set (T0 where A5
    returns a valid value on a library-covered case, scored as run). Without A5 Test-B runs only the
    gold-variable variant ('gold (measured)') is reported and the outputs carry no variant column
    where they never had one (router_testb_vs_arms.csv, router_testb_replication.csv).

Checkpoints: those of `testb_gaps.FAMILIES` that are also in `router_three_way.LABELS`, the nine
open-weight checkpoints. gpt-oss-120b has Test-B runs but uses an 8,192 program-token budget and is
reported separately from the nine-checkpoint router table.

Outputs under output/experiments/router_testb/: router_testb_operating_points.csv,
router_testb_tiers.csv, router_testb_vs_arms.csv, router_testb_library_audit.csv and
router_testb_replication.csv, which puts the T1 and T2 accuracy and their difference on Test-B next to
the committed test-set values (output/experiments/router/router_tiers.csv, gold variant).

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/router_testb.py [out_dir]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import outcome_taxonomy as tax  # noqa: E402
import router_three_way as rt  # noqa: E402
from formulate_failure_buckets import assert_arm_config  # noqa: E402
from paper_paired_stats import paired_gap  # noqa: E402
from testb_gaps import FAMILIES, ROOT, testb_files  # noqa: E402

LABELS = rt.LABELS
GOLD, EXTRACT = 'gold (measured)', 'extract'
GOLD_COLS = ['id', 'calculator_name', 'output_type', 'relevant_entities', 'ground_truth_answer', 'lower_limit', 'upper_limit']


def load_testb(fam, arm):
    files = testb_files(ROOT.format(fam=fam), arm)
    if not files:
        return None
    d = tax.read_rows(files, extra_cols=rt.EXTRA)
    assert_arm_config(d, arm, source=f'{fam}/{arm} (Test-B)')
    d['outcome'] = tax.outcome(d)
    d['valid'] = ~d.outcome.isin(tax.NO_ANSWER)
    for col in ('llm_call_count', 'normalized_prediction'):
        if col not in d:
            d[col] = np.nan
    return d


def gold_rows(fam='qwen', arm='E4'):
    """The Test-B cases with their gold variables, read from one committed results file (the runner
    copies these columns from the dataset row)."""
    f = testb_files(ROOT.format(fam=fam), arm)[0]
    return pd.read_csv(f, usecols=GOLD_COLS, low_memory=False).drop_duplicates('id').reset_index(drop=True)


def library_audit(gold):
    """Run the hand-written library on the gold variables of every Test-B case it implements.
    Returns one row per covered case: lib_answers (returned a value), lib_correct (scored correct)."""
    from audit_variable_matching import _resolves
    from run_medcalc_bench_free_text import score_prediction
    from tool_calculators import compute_tool_answer, variables_from_relevant_entities
    rows = []
    for row in gold[gold.calculator_name.apply(_resolves)].itertuples(index=False):
        answers, correct, note = False, False, ''
        try:
            res = compute_tool_answer(row.calculator_name, {'variables': variables_from_relevant_entities(row.relevant_entities)})
            answers = True
            correct = bool(score_prediction(raw_prediction=res.answer, output_type=row.output_type,
                                            ground_truth_answer=str(row.ground_truth_answer), lower_limit=str(row.lower_limit),
                                            upper_limit=str(row.upper_limit)).is_correct)
            note = '' if correct else f'got {res.answer} gt {row.ground_truth_answer}'
        except (ValueError, TypeError, SyntaxError, AttributeError, ZeroDivisionError) as exc:
            note = f'{type(exc).__name__}: {exc}'[:160]
        rows.append(dict(id=row.id, calculator_name=row.calculator_name, lib_answers=answers, lib_correct=correct, note=note))
    return pd.DataFrame(rows)


def assemble_testb(e4, a3, audit):
    """router_three_way.assemble on its extract path, with the measured library audit standing where
    Extract-Solve stands there: T0 where the library returned a value, scored as measured, zero calls."""
    lib = e4[['id', 'seed']].merge(audit[['id', 'lib_answers', 'lib_correct']], on='id', how='inner')
    lib = lib.rename(columns={'lib_answers': 'valid', 'lib_correct': 'is_correct'}).assign(llm_call_count=0.0)
    return rt.assemble(e4, a3, lib, set(audit.id), 'extract')


def tier_gap(r, draws=10000, seed=0):
    """Accuracy of the answer given in T1 minus T2, in points, with a calculator-cluster bootstrap
    interval (whole calculators resampled, seeds kept together). The router's premise is that this is
    positive."""
    g = r[r.tier.isin(['T1', 'T2'])].assign(c=lambda d: d.tier_correct.astype(float), one=1.0)
    p = g.pivot_table(index='calculator_name', columns='tier', values=['c', 'one'], aggfunc='sum', fill_value=0.0)
    for t in ('T1', 'T2'):
        for v in ('c', 'one'):
            if (v, t) not in p:
                p[(v, t)] = 0.0
    c1, n1, c2, n2 = (p[(v, t)].values for t in ('T1', 'T2') for v in ('c', 'one'))
    obs = 100 * (c1.sum() / n1.sum() - c2.sum() / n2.sum())
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(p), size=(draws, len(p)))
    with np.errstate(invalid='ignore', divide='ignore'):
        d = 100 * (c1[idx].sum(1) / n1[idx].sum(1) - c2[idx].sum(1) / n2[idx].sum(1))
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return round(float(obs), 2), f'[{lo:.2f}, {hi:.2f}]'


def comparisons_testb(r, fam, variant=GOLD):
    base = dict(ids=r.id.values, seeds=r.seed.values, calc=r.calculator_name.values)
    refs = {'E4 Program-Solve': rt.frame(**base, correct=r.prog_correct),
            'A3 Open-book arithmetic': rt.frame(**base, correct=r.arith_correct),
            'Library-first + Program-Solve': rt.frame(**base, correct=np.where(r.lib_answers, r.lib_correct, r.prog_correct))}
    rows = []
    for name in ('C2', 'C3'):
        rc = rt.frame(**base, correct=r.tier.isin(rt.POINTS[name]) & r.tier_correct)
        for ref, rf in refs.items():
            if (rc.correct.values == rf.correct.values).all():
                rows.append(dict(family=fam, point=name, reference=ref, router_acc=round(100 * rc.correct.mean(), 2),
                                 ref_acc=round(100 * rf.correct.mean(), 2), diff_pp=0.0, cluster95='identical by construction',
                                 case95='identical by construction', perm_p=np.nan, n_calc=int(rc.calculator.nunique()), variant=variant))
                continue
            g = paired_gap(rc, rf)
            rows.append(dict(family=fam, point=name, reference=ref, router_acc=g['solver_acc'], ref_acc=g['ref_acc'],
                             diff_pp=g['diff_pp'], cluster95=g['cluster95'], case95=g['case95'], perm_p=g['perm_p'], n_calc=g['n_calc'],
                             variant=variant))
    return rows


def replication_row(fam, r, test_tiers, variant=GOLD):
    """T1 and T2 accuracy on Test-B beside the committed test-set values of the same variant (the
    measured-library gold variant is set beside the test-set gold variant)."""
    t = {x: r[r.tier == x] for x in ('T1', 'T2')}
    gap, ci = tier_gap(r)
    row = dict(family=fam, model=LABELS[fam], testb_T1_share=round(100 * len(t['T1']) / len(r), 2),
               testb_T1_acc=round(100 * t['T1'].tier_correct.mean(), 2), testb_T2_share=round(100 * len(t['T2']) / len(r), 2),
               testb_T2_acc=round(100 * t['T2'].tier_correct.mean(), 2), testb_T1_minus_T2=gap, testb_cluster95=ci)
    if test_tiers is not None:
        s = test_tiers[(test_tiers.family == fam) & (test_tiers.variant == ('gold' if variant == GOLD else variant))].set_index('tier')
        if {'T1', 'T2'} <= set(s.index):
            row.update(test_T1_acc=s.acc_of_tier_answer['T1'], test_T2_acc=s.acc_of_tier_answer['T2'],
                       test_T1_minus_T2=round(s.acc_of_tier_answer['T1'] - s.acc_of_tier_answer['T2'], 2))
    row['separates_on_testb'] = bool(float(ci.strip('[]').split(',')[0]) > 0)
    row['variant'] = variant
    return row


def _frame(rows):
    """Rows to a frame; the variant column is dropped when every row is the gold variant, so that runs
    without A5 Test-B files write the files exactly as before the extract variant existed."""
    df = pd.DataFrame(rows)
    if 'variant' in df and set(df.variant) <= {GOLD}:
        df = df.drop(columns='variant')
    return df


def families():
    return [f for f in FAMILIES if f in LABELS]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    out = Path(argv[0] if argv else 'output/experiments/router_testb'); out.mkdir(parents=True, exist_ok=True)
    gold = gold_rows()
    audit = library_audit(gold)
    per = audit.groupby('calculator_name').agg(n_cases=('id', 'size'), n_answers=('lib_answers', 'sum'), n_correct=('lib_correct', 'sum'),
                                               sample_note=('note', lambda s: ' | '.join(sorted(set(x for x in s if x))[:2]))).reset_index()
    per.to_csv(out / 'router_testb_library_audit.csv', index=False)
    print(f'library on Test-B gold variables: {len(audit)} cases, {audit.calculator_name.nunique()} calculators, '
          f'{int(audit.lib_answers.sum())} answered, {int(audit.lib_correct.sum())} correct')
    tt = Path('output/experiments/router/router_tiers.csv'); test_tiers = pd.read_csv(tt) if tt.exists() else None
    pts, tiers, comps, rep = [], [], [], []
    for fam in families():
        e4, a3 = load_testb(fam, 'E4'), load_testb(fam, 'A3')
        if e4 is None or a3 is None:
            print(f'{fam}: no Test-B runs, skipped'); continue
        assert e4.seed.nunique() == 5 and set(e4.id) == set(gold.id) and len(e4) == 5 * len(gold), (fam, e4.seed.nunique(), len(e4))
        variants = [(GOLD, assemble_testb(e4, a3, audit))]
        a5 = load_testb(fam, 'A5')
        if a5 is not None:
            assert set(a5.id) <= set(gold.id), (fam, 'A5 Test-B ids outside Test-B')
            variants.append((EXTRACT, rt.assemble(e4, a3, a5, set(audit.id), 'extract')))
        for variant, r in variants:
            pts += [dict(p, variant=variant) for p in rt.operating_points(r, fam, 'gold')]
            tiers += [dict(t, variant=variant) for t in rt.tier_rows(r, fam, 'gold')]
            comps += comparisons_testb(r, fam, variant)
            rep.append(replication_row(fam, r, test_tiers, variant))
    pd.DataFrame(pts).to_csv(out / 'router_testb_operating_points.csv', index=False)
    pd.DataFrame(tiers).to_csv(out / 'router_testb_tiers.csv', index=False)
    _frame(comps).to_csv(out / 'router_testb_vs_arms.csv', index=False)
    _frame(rep).to_csv(out / 'router_testb_replication.csv', index=False)
    print(_frame(rep).to_string(index=False))


if __name__ == '__main__':
    main()
