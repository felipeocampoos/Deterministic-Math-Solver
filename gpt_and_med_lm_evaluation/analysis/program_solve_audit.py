"""The two halves of #89 that apply to the Program-Solve arm: abstention
accounting per family and arm, and the formula-recall audit from the stored
programs.

Abstention: for every program arm on disk, the outcome of every case-seed row
under the taxonomy in analysis/outcome_taxonomy.py, the tool_status split
inside the two failure buckets (program_invalid, program_rejected,
program_error, program_bad_return), accuracy on all cases and on attempted
cases only, and accuracy on the 60 date cases, which the tree arm could not
express and the sandbox can.

The taxonomy is shared with analysis/review2_breakdown.py so that this table
(S6) and the breakdown table (S12) count the same rows the same way: S6's
not-attempted total is generation_failure plus execution_failure, and S12's
no-valid-answer total adds the unparseable rows, the computed ones whose
returned value the scorer could not read.

Recall audit: the blind arm (E1) writes the formula from memory; the
open-book program arm (E4) is handed it. A case-seed pair where E4 is right
and E1 is wrong is a recall failure with the execution path held fixed.
Grouped by calculator: how often recall fails, on how many seeds, whether it
fails on every seed (a deterministic misremembering), and the formula text
the model wrote most often when it failed, next to the text it echoed when
handed the formula. The same audit is repeated against Extract-Solve (A5) on
the covered 440, which is the comparison the issue originally named.

Zero model calls; reads the committed per-case CSVs.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/program_solve_audit.py [out_dir]
"""
import sys, glob
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formulate_failure_buckets import ARM_METHODS
import outcome_taxonomy as tax

FAMILIES = ['qwen', 'qwen32b', 'mistral', 'phi35']
PROGRAM_ARMS = ['E1', 'E4', 'E5', 'E1V', 'E1R', 'E1RV']


def load(fam, arm, leaf, fallback=False):
    root = f'output/experiments/medcalc_bench_decomp_ladder_{fam}'
    ps = [p for p in sorted(glob.glob(f'{root}/{arm}/test/*/*/{ARM_METHODS[arm]}/*/{leaf}/results_*.csv')) if 'quarantine' not in p]
    if not ps and leaf != 'all' and fallback:
        # A reference run over the full 1,100 joins a covered-subset run on
        # case id; the merge keeps the intersection.
        ps = [p for p in sorted(glob.glob(f'{root}/{arm}/test/*/*/{ARM_METHODS[arm]}/*/all/results_*.csv')) if 'quarantine' not in p]
    if not ps:
        return None
    df = tax.read_rows(ps, extra_cols=['formulate_formula_text'])
    df['outcome'] = tax.outcome(df)
    return df


def abstention():
    rows = []
    for fam in FAMILIES:
        for arm in PROGRAM_ARMS:
            for leaf in ['all', 'covered_all']:
                d = load(fam, arm, leaf)
                if d is None:
                    continue
                st = d.tool_status.value_counts()
                comp = d[d.tool_status == 'computed']
                dates = d[d.output_type == 'date']
                c = tax.counts(d.outcome)
                rows.append(dict(family=fam, arm=arm, leaf=leaf, seeds=int(d.seed.nunique()), n=int(d.id.nunique()),
                                 computed=int(st.get('computed', 0)), program_invalid=int(st.get('program_invalid', 0)),
                                 program_rejected=int(st.get('program_rejected', 0)), program_error=int(st.get('program_error', 0)),
                                 program_bad_return=int(st.get('program_bad_return', 0)),
                                 program_timeout=int(st.get('program_timeout', 0)),
                                 **c,
                                 no_answer_pct=round(100 * c['no_answer'] / c['n_rows'], 2),
                                 attempt_rate=round(len(comp) / len(d) * 100, 2),
                                 acc_all=round(d.is_correct.mean() * 100, 2), acc_computed=round(comp.is_correct.mean() * 100, 2),
                                 acc_dates=round(dates.is_correct.mean() * 100, 2) if len(dates) else float('nan')))
    out = pd.DataFrame(rows)
    # The taxonomy's two failure buckets must be exactly the non-computed
    # tool_status rows, and its correct count exactly is_correct.
    assert (out.not_attempted == out.n_rows - out.computed).all(), 'not attempted disagrees with the tool_status split'
    assert (out.generation_failure == out.program_invalid).all(), 'generation failure is not the no-program status'
    assert (out.execution_failure == out.program_rejected + out.program_error + out.program_bad_return + out.program_timeout).all(), \
        'execution failure is not the sandbox statuses'
    return out


def recall_audit(fam, reference, leaf):
    e1, ref = load(fam, 'E1', leaf), load(fam, reference, leaf, fallback=True)
    if e1 is None or ref is None:
        return None
    e1 = e1.rename(columns={'is_correct': 'is_correct_e1', 'formulate_formula_text': 'formulate_formula_text_e1'})
    ref = ref.rename(columns={'is_correct': 'is_correct_ref', 'formulate_formula_text': 'formulate_formula_text_ref'})
    keep = [c for c in ['id', 'seed', 'is_correct_ref', 'formulate_formula_text_ref'] if c in ref]
    m = e1.merge(ref[keep], on=['id', 'seed'])
    rows = []
    for calc, g in m.groupby('calculator_name'):
        ref_right = g[g.is_correct_ref]
        fail = ref_right[~ref_right.is_correct_e1]
        if len(ref_right) == 0:
            continue
        per_case = ref_right.groupby('id').is_correct_e1.mean()
        written = fail.formulate_formula_text_e1.dropna()
        echoed = ref_right.formulate_formula_text_ref.dropna() if 'formulate_formula_text_ref' in ref_right else pd.Series(dtype=str)
        rows.append(dict(family=fam, reference=reference, leaf=leaf, calculator=calc,
                         ref_right=len(ref_right), recall_fail=len(fail), fail_rate=round(len(fail) / len(ref_right) * 100, 1),
                         seeds_affected=int(fail.seed.nunique()),
                         deterministic=bool(len(per_case) and (per_case == 0).mean() >= 0.9),
                         formula_written=(written.mode().iloc[0] if len(written) else ''),
                         formula_echoed=(echoed.mode().iloc[0] if len(echoed) else '')))
    return pd.DataFrame(rows).sort_values(['fail_rate', 'ref_right'], ascending=False)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/program_solve_audit')
    out.mkdir(parents=True, exist_ok=True)
    ab = abstention(); ab.to_csv(out / 'abstention.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 60)
    print(ab.to_string(index=False))
    audits = []
    for fam in FAMILIES:
        for reference, leaf in [('E4', 'all'), ('A5', 'covered_all')]:
            a = recall_audit(fam, reference, leaf)
            if a is not None and len(a):
                audits.append(a)
    audit = pd.concat(audits, ignore_index=True)
    audit.to_csv(out / 'recall_audit.csv', index=False)
    for (fam, reference), g in audit.groupby(['family', 'reference']):
        print(f'\n== {fam} E1 against {reference}: {int(g.recall_fail.sum())} recall failures on {int(g.ref_right.sum())} reference-correct pairs, '
              f'{int(g.deterministic.sum())} calculators deterministic')
        print(g[['calculator', 'ref_right', 'recall_fail', 'fail_rate', 'seeds_affected', 'deterministic', 'formula_written']].head(12).to_string(index=False))


if __name__ == '__main__':
    main()
