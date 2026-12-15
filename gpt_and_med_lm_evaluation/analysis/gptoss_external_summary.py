"""gpt-oss-120b outside the test set: one table of the paired gaps, and what the empty responses could change.

  python analysis/gptoss_external_summary.py [--tex out.tex]      (run from gpt_and_med_lm_evaluation/)

Rows are read from the read-outs that already hold them: testb/testb_gaps.csv (Test-B, with the test set
alongside), cmedcalc_numeric/gaps.csv, and gptoss_external/mimic_gaps.csv (the gptoss rows of the three
MIMIC-IV gaps.csv files, computed on the cluster against the full results and copied here because the
per-case MIMIC rows are hashed in the repository). Nothing is recomputed for those rows.

The bound is computed here. gpt-oss sometimes returns no final answer because its reasoning uses the whole
completion budget; after three such responses the runner records an empty prediction, scored as wrong
(tests/test_call_model_empty_content.py). Only Open-book arithmetic was affected. The test-set Open-book
arms ran before that rule and have no empty rows. `empty_as_correct` recomputes each affected contrast
with every empty Open-book row counted as correct, the most the rule can have cost Open-book arithmetic.

Writes gptoss_external/summary.csv and, with --tex, the table of the journal draft.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import as_frame, paired_gap  # noqa: E402

EXP = Path('output/experiments')
OUT = EXP / 'gptoss_external'
LADDER = 'medcalc_bench_decomp_ladder_gptoss'
COLS = ['id', 'seed', 'is_correct', 'calculator_name', 'raw_prediction']
SOLVERS = (('E4', 'Program-Solve'), ('E1', 'Blind Program-Solve'))
MAX_CAPTION_WORDS = 50
CAPTION = ('gpt-oss-120b: Program-Solve and Blind Program-Solve minus Open-book arithmetic (pp), five seeds, '
           '95\\% calculator-cluster bootstrap intervals. Program arms at 8{,}192 program tokens.')
NOTE = ('Open-book arithmetic reads the whole note. Lower bound: the same Program-Solve gap with every empty Open-book '
        'response counted as correct (Test-B only; no other row has empty responses). MIMIC-IV rows are computed on the '
        'cluster. Sources: Table~\\ref{tab:s-sources}.')


def per_case(root, arm, split, leaf):
    files = sorted(glob.glob(f'{EXP}/{root}/{arm}/{split}/*/*/*/*/{leaf}/results_*.csv'))
    if len(files) != 5:
        raise FileNotFoundError(f'{root}/{arm}/{split}/{leaf}: expected 5 results files, found {len(files)}')
    df = pd.concat(pd.read_csv(f, usecols=COLS) for f in files).drop_duplicates(['seed', 'id'], keep='last')
    df['is_correct'] = df['is_correct'].astype(str) == 'True'
    df['empty'] = df['raw_prediction'].isna() | (df['raw_prediction'].astype(str).str.strip() == '')
    return df


def empty_as_correct(df):
    out = df.copy()
    out.loc[out['empty'], 'is_correct'] = True
    return out


def bound_rows(draws=10000):
    """Contrasts whose Open-book arm has empty predictions, recomputed with those rows counted as correct."""
    rows = []
    tb = {arm: per_case(LADDER, arm, 'train', 'testb_ids_all') for arm in ('A3', 'E4', 'E1')}
    for solver, _ in SOLVERS:
        g = paired_gap(as_frame(tb[solver]), as_frame(empty_as_correct(tb['A3'])), draws=draws)
        rows.append(dict(set='Test-B', solver=solver, reference='A3', empty_reference_rows=int(tb['A3']['empty'].sum()),
                         n_rows=len(tb['A3']), bound_ref_acc=g['ref_acc'], bound_diff_pp=g['diff_pp'], bound_cluster95=g['cluster95']))
    full = per_case(LADDER + '_a3_fullnote', 'A3', 'test', 'all')
    w250 = per_case(LADDER + '_a3_w250_cat2', 'A3', 'test', 'all')
    e4 = per_case(LADDER + '_e4_p8192', 'E4', 'test', 'all')
    for name, a, b in (('A3full - A3w250_cat2', full, w250), ('E4_p8192 - A3w250_cat2', e4, w250)):
        g = paired_gap(as_frame(a), as_frame(empty_as_correct(b)), draws=draws)
        rows.append(dict(set='test set', solver=name.split(' - ')[0], reference='A3w250_cat2', empty_reference_rows=int(w250['empty'].sum()),
                         n_rows=len(w250), bound_ref_acc=g['ref_acc'], bound_diff_pp=g['diff_pp'], bound_cluster95=g['cluster95']))
    rows.append(dict(set='test set', solver='A3full', reference='', empty_reference_rows=int(full['empty'].sum()), n_rows=len(full)))
    return pd.DataFrame(rows)


def gap_rows():
    """One row per set and solver, read from the committed read-outs."""
    rows = []
    tb = pd.read_csv(EXP / 'testb' / 'testb_gaps.csv'); tb = tb[tb.family == 'gptoss']
    for _, r in tb.iterrows():
        rows.append(dict(set='MedCalc-Bench test set', solver=r.solver, n_cases=1100, n_calc=55, solver_acc=r.test_solver_acc,
                         ref_acc=r.test_ref_acc, diff_pp=r.test_diff_pp, cluster95=r.test_cluster95, source='testb/testb_gaps.csv (test_ columns)'))
    for _, r in tb.iterrows():
        rows.append(dict(set='Test-B', solver=r.solver, n_cases=r.n_cases, n_calc=r.n_calc, solver_acc=r.solver_acc, ref_acc=r.ref_acc,
                         diff_pp=r.diff_pp, cluster95=r.cluster95, perm_p=r.perm_p, source='testb/testb_gaps.csv'))
    cm = pd.read_csv(EXP / 'cmedcalc_numeric' / 'gaps.csv'); cm = cm[cm.family == 'gptoss'].assign(set='CMedCalc-Bench', source='cmedcalc_numeric/gaps.csv')
    frames = [cm]
    mim = OUT / 'mimic_gaps.csv'
    if mim.exists():
        m = pd.read_csv(mim)
        names = {'mimic_calc': 'MIMIC-IV v1', 'mimic_calc_v2': 'MIMIC-IV v2', 'mimic_calc_all': 'MIMIC-IV v1 and v2'}
        frames.append(m.assign(set=m.dataset.map(names), source='gptoss_external/mimic_gaps.csv'))
    for f in frames:
        for _, r in f.iterrows():
            rows.append(dict(set=r['set'], solver=r.solver, n_cases=r.n_cases, n_calc=r.n_calc, solver_acc=r.solver_acc, ref_acc=r.ref_acc,
                             diff_pp=r.diff_pp, cluster95=r.cluster95, perm_p=r.perm_p, solver_no_value_rate=r.solver_no_value_rate, source=r.source))
    return pd.DataFrame(rows)


def caption_words(text):
    import re
    t = re.sub(r'\\[a-zA-Z]+\*?', ' ', text)
    return len(re.sub(r'[{}$~%\\]', ' ', t).split())


def tex(summary, bounds):
    assert caption_words(CAPTION) <= MAX_CAPTION_WORDS, caption_words(CAPTION)
    b = bounds[(bounds['set'] == 'Test-B') & (bounds.solver == 'E4')].iloc[0]
    lines = ['\\begin{table}[!htbp]', '\\centering', '\\small', '\\setlength{\\tabcolsep}{4pt}', '\\begin{tabular}{lrrrlrl}', '\\toprule',
             '& & \\textbf{Open-} & \\multicolumn{2}{c}{\\textbf{Program-Solve}} & \\multicolumn{2}{c}{\\textbf{Blind Program-Solve}} \\\\',
             '\\textbf{Set} & \\textbf{Cases / calc.} & \\textbf{book} & \\textbf{Gap} & \\textbf{95\\% CI} & \\textbf{Gap} & \\textbf{95\\% CI} \\\\', '\\midrule']
    for name in summary['set'].drop_duplicates():
        s = summary[summary['set'] == name].set_index('solver')
        e4, e1 = s.loc['E4'], s.loc['E1']
        cases = f'{int(e4.n_cases):,}'.replace(',', '{,}')
        lines.append(f"{name} & {cases} / {int(e4.n_calc)} & {e4.ref_acc:.2f} & ${e4.diff_pp:+.2f}$ & ${e4.cluster95}$ & ${e1.diff_pp:+.2f}$ & ${e1.cluster95}$ \\\\")
        if name == 'Test-B':
            lines.append(f"\\quad lower bound & & {b.bound_ref_acc:.2f} & ${b.bound_diff_pp:+.2f}$ & ${b.bound_cluster95}$ & & \\\\")
    lines += ['\\bottomrule', '\\end{tabular}', f'\\caption{{\\new{{{CAPTION}}}}}', '\\label{tab:gptoss}', f'\\tabnote{{\\new{{{NOTE}}}}}', '\\end{table}']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--tex'); ap.add_argument('--draws', type=int, default=10000)
    a = ap.parse_args(argv)
    summary, bounds = gap_rows(), bound_rows(a.draws)
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / 'summary.csv', index=False)
    bounds.to_csv(OUT / 'empty_content_bound.csv', index=False)
    print(summary.drop(columns=['source']).to_string(index=False)); print(bounds.to_string(index=False))
    if a.tex:
        Path(a.tex).write_text(tex(summary, bounds), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
