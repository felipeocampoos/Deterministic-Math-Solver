"""The five supplement tables that were typed by hand in the journal draft, built from committed CSVs (#180).

  tab:s-external-acc    accuracy and no-value rate on the two external datasets
  tab:s-external-split  Program-Solve minus Open-book by output type on the two external datasets
  tab:s-mimic-v2        the MIMIC-IV extension: v1, v2 and the combined set
  tab:s-power           power of the Program-Solve minus Open-book comparison, test set, Test-B and projection
  tab:s-testb           Test-B against the test set

Every cell is read from a CSV: `cmedcalc_numeric/gaps.csv`, `mimic_calc/gaps.csv`, `mimic_calc_v2/gaps.csv`,
`mimic_calc_all/gaps.csv`, `testb/testb_gaps.csv`, `paper_paired_stats.csv`,
`prospective_power/prospective_power_components.csv`, `prospective_power/prospective_power_targets.csv` and
`repair_recovery/repair_recovery.csv` (the MedCalc-Bench no-value rate of Program-Solve). Captions are held to
50 words; longer detail is a note under the table. `tests/test_build_external_tables.py` pins the table bodies to the text in the journal draft, so a
change in a CSV shows up as a failing test and not as a silent difference between paper and repository.

No model calls. Usage, from gpt_and_med_lm_evaluation/:
  python analysis/build_external_tables.py [out.tex]   (default output/experiments/supplement_external_tables.tex)
"""
import re
import sys
from pathlib import Path

import pandas as pd

EXP = Path('output/experiments')
# Qwen checkpoints first, then by MedCalc-Bench gap, as in the main-text table
ORDER = [('qwencoder', 'Qwen2.5-Coder-7B'), ('qwen72b', 'Qwen2.5-72B-AWQ'), ('qwen32b', 'Qwen2.5-32B-AWQ'), ('qwen', 'Qwen2.5-7B'),
         ('medgemma4b', 'MedGemma-4B'), ('phi35', 'Phi-3.5-mini'), ('medgemma27b', 'MedGemma-27B'), ('llama', 'Llama-3.1-8B'),
         ('mistral', 'Mistral-7B')]
POWER_ORDER = ['qwencoder', 'qwen72b', 'qwen32b', 'qwen', 'medgemma4b', 'phi35', 'medgemma27b', 'llama', 'mistral']
NAME = dict(ORDER)


def gap(x):
    return f'${x:+.2f}$'


def ci(s):
    return f'${s}$'


def _gaps(exp, name):
    d = pd.read_csv(exp / name / 'gaps.csv')
    return {s: d[d.solver == s].set_index('family') for s in ('E4', 'E1')}


def _wrap(lines, caption, label, resize):
    head = ['\\begin{table}[!htbp]', '\\centering', '\\small']
    note = None
    if isinstance(caption, tuple):
        caption, note = caption
    n_words = caption_words(caption)
    if n_words > MAX_CAPTION_WORDS:
        raise ValueError(f'{label}: caption has {n_words} words, the limit is {MAX_CAPTION_WORDS}; move detail to the note')
    tail = ['\\bottomrule', '\\end{tabular}}' if resize else '\\end{tabular}', f'\\caption{{{caption}}}', f'\\label{{{label}}}']
    if note:
        tail.append(f'\\par\\vspace{{2pt}}{{\\footnotesize\\raggedright\\emph{{Note.}} {note}\\par}}')
    tail.append('\\end{table}')
    return '\n'.join(head + lines + tail)


def body_external_acc(exp=EXP):
    cm, mi = _gaps(exp, 'cmedcalc_numeric'), _gaps(exp, 'mimic_calc')
    rr = pd.read_csv(exp / 'repair_recovery' / 'repair_recovery.csv')
    nv = rr[(rr.base_arm == 'E4') & (rr.leaf == 'all')].set_index('family').no_value_rate_base
    rows = []
    for f, label in ORDER:
        cells = [label, f'{nv[f]:.1f}']
        for g in (cm, mi):
            cells += [f"{g['E4'].ref_acc[f]:.2f}", f"{g['E4'].solver_acc[f]:.2f}", f"{g['E1'].solver_acc[f]:.2f}", f"{g['E4'].solver_no_value_rate[f]:.1f}"]
        rows.append(' & '.join(cells) + ' \\\\')
    return rows


def body_external_split(exp=EXP):
    cm, mi = _gaps(exp, 'cmedcalc_numeric')['E4'], _gaps(exp, 'mimic_calc')['E4']
    rows = []
    for f, label in ORDER:
        cells = [label]
        for g in (cm, mi):
            cells += [gap(g.decimal_diff_pp[f]), ci(g.decimal_cluster95[f]), gap(g.integer_diff_pp[f]), ci(g.integer_cluster95[f])]
        rows.append(' & '.join(cells) + ' \\\\')
    return rows, dict(cm_dec=int(cm.decimal_n_cases.iloc[0]), cm_int=int(cm.integer_n_cases.iloc[0]),
                      mi_dec=int(mi.decimal_n_cases.iloc[0]), mi_int=int(mi.integer_n_cases.iloc[0]))


def body_mimic_v2(exp=EXP):
    v1, v2, al = (_gaps(exp, n) for n in ('mimic_calc', 'mimic_calc_v2', 'mimic_calc_all'))
    rows = []
    for f, label in ORDER:
        cells = [label]
        for g in (v1, v2, al):
            cells += [gap(g['E4'].diff_pp[f]), ci(g['E4'].cluster95[f])]
        cells += [gap(al['E1'].diff_pp[f]), f"{v2['E4'].solver_no_value_rate[f]:.1f}"]
        rows.append(' & '.join(cells) + ' \\\\')
    sizes = {k: (int(g['E4'].n_cases.iloc[0]), int(g['E4'].n_calc.iloc[0])) for k, g in (('v1', v1), ('v2', v2), ('all', al))}
    return rows, sizes


def body_power(exp=EXP):
    p = pd.read_csv(exp / 'paper_paired_stats.csv')
    p = p[(p.solver == 'E4') & (p.reference == 'A3') & (p.leaf == 'all')].set_index('family')
    t = pd.read_csv(exp / 'testb' / 'testb_gaps.csv')
    t = t[(t.solver == 'E4') & (t.reference == 'A3')].set_index('family')
    c = pd.read_csv(exp / 'prospective_power' / 'prospective_power_components.csv').set_index('family')
    g = pd.read_csv(exp / 'prospective_power' / 'prospective_power_targets.csv')
    need = g[(g.target_pp == 5.0) & (g.cases_per_calc == 20)].set_index('family').calculators_needed
    rows = []
    for f in POWER_ORDER:
        cells = [NAME[f], gap(p.diff_pp[f]), f'{p.icc[f]:.2f}', f'{p.mde80_cluster[f]:.2f}', gap(t.diff_pp[f]), f'{t.icc[f]:.2f}', f'{t.mde80_cluster[f]:.2f}']
        cells += [f'{100 * c.calc_share_of_se2_now[f]:.1f}', f'{c.mde80_at_55_calcs_100_cases[f]:.2f}', f'{int(need[f])}'] if f in c.index else ['--', '--', '--']
        rows.append(' & '.join(cells) + ' \\\\')
    return rows


def body_testb(exp=EXP):
    t = pd.read_csv(exp / 'testb' / 'testb_gaps.csv')
    e4, e1 = (t[t.solver == s].set_index('family') for s in ('E4', 'E1'))
    rows = [' & '.join([label, f'{e4.ref_acc[f]:.2f}', f'{e4.solver_acc[f]:.2f}', gap(e4.diff_pp[f]), ci(e4.cluster95[f]), gap(e4.test_diff_pp[f]),
                        ci(e4.test_cluster95[f]), gap(e1.diff_pp[f])]) + ' \\\\' for f, label in ORDER]
    return rows, (int(e4.n_cases.iloc[0]), int(e4.n_calc.iloc[0]))


def _t_external_acc(exp, cap):
    B = '\\textbf'
    return _wrap(['\\setlength{\\tabcolsep}{3.5pt}', '\\begin{tabular}{lrrrrrrrrr}', '\\toprule',
                        f'& {B}{{MCB}} & \\multicolumn{{4}}{{c}}{{{B}{{CMedCalc-Bench}}}} & \\multicolumn{{4}}{{c}}{{{B}{{MIMIC-IV}}}} \\\\',
                        f'{B}{{Family}} & {B}{{NV}} & {B}{{Open-book}} & {B}{{Program}} & {B}{{Blind}} & {B}{{NV}} & {B}{{Open-book}} & {B}{{Program}} & {B}{{Blind}} & {B}{{NV}} \\\\',
                        '\\midrule'] + body_external_acc(exp), cap['tab:s-external-acc'], 'tab:s-external-acc', False)


def _t_external_split(exp, cap):
    B = '\\textbf'
    rows, n = body_external_split(exp)
    return _wrap(['\\setlength{\\tabcolsep}{4pt}', '\\resizebox{\\linewidth}{!}{%', '\\begin{tabular}{lrlrlrlrl}', '\\toprule',
                        f'& \\multicolumn{{4}}{{c}}{{{B}{{CMedCalc-Bench}}}} & \\multicolumn{{4}}{{c}}{{{B}{{MIMIC-IV}}}} \\\\',
                        f"& \\multicolumn{{2}}{{c}}{{Decimal ({n['cm_dec']})}} & \\multicolumn{{2}}{{c}}{{Integer ({n['cm_int']})}} & \\multicolumn{{2}}{{c}}{{Decimal ({n['mi_dec']})}} & \\multicolumn{{2}}{{c}}{{Integer ({n['mi_int']})}} \\\\",
                        f'{B}{{Family}}' + f' & {B}{{Gap}} & {B}{{95\\% CI}}' * 4 + ' \\\\', '\\midrule'] + rows,
                       cap['tab:s-external-split'], 'tab:s-external-split', True)


def _t_mimic_v2(exp, cap):
    B = '\\textbf'
    rows, z = body_mimic_v2(exp)
    return _wrap(['\\setlength{\\tabcolsep}{3.5pt}', '\\resizebox{\\linewidth}{!}{%', '\\begin{tabular}{lrlrlrlrr}', '\\toprule',
                        f'& \\multicolumn{{2}}{{c}}{{{B}{{MIMIC-IV v1}}}} & \\multicolumn{{2}}{{c}}{{{B}{{v2}}}} & \\multicolumn{{2}}{{c}}{{{B}{{v1+v2}}}} & & \\\\',
                        '& ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{z[k][0]} cases, {z[k][1]} calc.}}' for k in ('v1', 'v2', 'all')) + f' & {B}{{Blind}} & {B}{{NV v2}} \\\\',
                        f'{B}{{Family}}' + f' & {B}{{Gap}} & {B}{{95\\% CI}}' * 3 + f' & {B}{{v1+v2}} & {B}{{(\\%)}} \\\\', '\\midrule'] + rows,
                       cap['tab:s-mimic-v2'], 'tab:s-mimic-v2', True)


def _t_power(exp, cap):
    B = '\\textbf'
    return _wrap(['\\setlength{\\tabcolsep}{4pt}', '\\resizebox{\\linewidth}{!}{%', '\\begin{tabular}{lrrrrrrrrr}', '\\toprule',
                        f'& \\multicolumn{{3}}{{c}}{{{B}{{Test set, 1{{,}}100}}}} & \\multicolumn{{3}}{{c}}{{{B}{{Test-B, 1{{,}}096}}}} & \\multicolumn{{3}}{{c}}{{{B}{{Projection, test set}}}} \\\\',
                        '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}',
                        f'{B}{{Family}}' + f' & {B}{{Gap}} & {B}{{ICC}} & {B}{{MDE80}}' * 2
                        + f' & \\shortstack{{{B}{{Calc.}}\\\\{B}{{share (\\%)}}}} & \\shortstack{{{B}{{MDE80,}}\\\\{B}{{100/calc.}}}} & \\shortstack{{{B}{{Calc.\\ for}}\\\\{B}{{5pp}}}} \\\\',
                        '\\midrule'] + body_power(exp), cap['tab:s-power'], 'tab:s-power', True)


def _t_testb(exp, cap):
    B = '\\textbf'
    rows, (n_cases, n_calc) = body_testb(exp)
    # Eight columns: Family | Test-B Open-book, Program, Gap, 95% CI | test-set Gap, 95% CI | Test-B Blind gap.
    # The Test-B span covers columns 2 to 5 only, the test-set span 6 to 7, and the Blind gap (a Test-B number)
    # carries its own Test-B header so it never sits under the MedCalc-Bench test span.
    return _wrap(['\\setlength{\\tabcolsep}{4pt}', '\\resizebox{\\linewidth}{!}{%', '\\begin{tabular}{lrrrlrlr}', '\\toprule',
                        f'& \\multicolumn{{4}}{{c}}{{{B}{{Test-B ({n_cases:,} cases, {n_calc} calc.)}}}} & \\multicolumn{{2}}{{c}}{{{B}{{MedCalc-Bench test}}}} & {B}{{Test-B}} \\\\'.replace(',', '{,}', 1),
                        '\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}',
                        f'{B}{{Family}} & {B}{{Open-book}} & {B}{{Program}} & {B}{{Gap}} & {B}{{95\\% CI}} & {B}{{Gap}} & {B}{{95\\% CI}} & {B}{{Blind gap}} \\\\',
                        '\\midrule'] + rows, cap['tab:s-testb'], 'tab:s-testb', True)


TABLES = {'tab:s-external-acc': _t_external_acc, 'tab:s-external-split': _t_external_split, 'tab:s-mimic-v2': _t_mimic_v2,
          'tab:s-power': _t_power, 'tab:s-testb': _t_testb}


def build_tables(exp=EXP, captions=None):
    """{label: LaTeX} for every table whose source CSVs exist; a table with a missing source is left out
    and named in `skipped` (the MIMIC-IV tables until their CSVs are on the branch)."""
    cap = captions or CAPTIONS
    built, skipped = {}, {}
    for label, fn in TABLES.items():
        try:
            built[label] = fn(Path(exp), cap)
        except FileNotFoundError as exc:
            skipped[label] = str(exc.filename)
    return built, skipped


MAX_CAPTION_WORDS = 50


def caption_words(text):
    """Words in a caption as a reader counts them: one per math span, command names not counted."""
    t = text.replace('\\_', '_').replace('{,}', ',')
    t = re.sub(r'\$[^$]*\$', ' X ', t)
    t = re.sub(r'\\[a-zA-Z]+\*?', ' ', t)
    t = re.sub(r'\\.', ' ', t)
    t = re.sub(r'[{}~]', ' ', t)
    return len([w for w in t.split() if re.search(r'[A-Za-z0-9]', w)])


# label: caption, or (caption, note). Captions are held to MAX_CAPTION_WORDS; the note is set under the table.
# Sources and pull requests are listed once, in the journal's sources table, not in each caption.
CAPTIONS = {
    'tab:s-external-acc':
        '\\new{Accuracy (\\%, five-seed mean) of Open-book arithmetic, Program-Solve and Blind Program-Solve on the two '
        'external datasets, with the Program-Solve no-value rate (NV, \\%) on each dataset and on MedCalc-Bench (MCB) '
        'for comparison (\\S\\ref{sec:external}).}',
    'tab:s-external-split': (
        '\\new{Program-Solve minus Open-book (pp) split by output type on the external datasets: decimal-valued '
        'equation calculators against integer-valued scores (case counts in parentheses), calculator-cluster 95\\% '
        'intervals (\\S\\ref{sec:external}).}',
        '\\new{The decimal-versus-integer split follows each dataset\'s \\texttt{output\\_type} classification, '
        'which places MELD-Na (UNOS/OPTN) in the decimal column on MIMIC-IV (140 decimal cases across seven '
        'calculators; 86 integer cases across five score calculators).}'),
    'tab:s-mimic-v2': (
        '\\new{MIMIC-IV extended to 25 calculators: Program-Solve minus Open-book arithmetic (pp), five seeds, '
        'calculator-cluster 95\\% intervals, on the first build (v1), the thirteen added decimal-valued calculators '
        '(v2) and both. Blind: Blind Program-Solve minus Open-book on v1+v2. NV: Program-Solve no-value rate on v2.}',
        '\\new{v2 adds thirteen MedCalc-Bench calculators whose inputs are all numeric structured values (CKD-EPI 2021, '
        'sodium correction for hyperglycemia, delta gap and ratio and their albumin-corrected forms, FIB-4, free water '
        'deficit, body surface area, ideal and adjusted body weight, Cockcroft-Gault creatinine clearance, calculated '
        'LDL), 20 cases each (19 for creatinine clearance), every numeric input verbatim in the discharge summary; '
        'gold follows MedCalc-Bench\'s implementations and reproduces all 260 MedCalc-Bench test rows of these '
        'calculators. Twelve admissions appear in both builds under different calculators; the calculator-cluster '
        'bootstrap treats them as independent, so the v1+v2 intervals are slightly optimistic at the patient level.}'),
    'tab:s-power': (
        '\\new{Power of the Program-Solve minus Open-book comparison with 55 calculator clusters, five seeds '
        '(\\S\\ref{sec:method}, \\emph{Power}). Gap: paired gap (pp). ICC: intraclass correlation of the per-row '
        'difference within calculators. MDE80: minimum detectable effect (pp) at 80\\% power. The last three columns '
        'project from the test-set variance components.}',
        '\\new{ICC is the column of Table~\\ref{tab:s5-paired}. MDE80 is at two-sided $\\alpha = 0.05$, 2.80 '
        'cluster-robust standard errors. Calc.\\ share: the calculator variance term as a share of the gap\'s squared '
        'standard error at the observed design, from nested method-of-moments components. MDE80, 100/calc.: the same '
        '55 calculators with 100 cases each. Calc.\\ for 5pp: calculators of 20 cases each needed for an MDE80 of 5pp. '
        'The projection assumes new calculators vary as these 55 do and exists for five checkpoints only.}'),
    'tab:s-testb': (
        '\\new{Test-B: Program-Solve against Open-book arithmetic on 1{,}096 note-disjoint cases from the MedCalc-Bench '
        'train split (20 per calculator), five seeds, same arm flags as the test set. Accuracy (\\%), gap (pp) with '
        'calculator-cluster 95\\% interval, the test-set gap, and the Blind Program-Solve minus Open-book gap on Test-B.}',
        '\\new{Signs of the two point estimates agree in all nine checkpoints; the intervals, not the signs, carry the '
        'uncertainty.}'),
}


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else EXP / 'supplement_external_tables.tex')
    built, skipped = build_tables()
    out.write_text('\n\n'.join(built.values()) + '\n')
    print(f'wrote {out}: {", ".join(built)}')
    for label, missing in skipped.items():
        print(f'skipped {label}: {missing} not found')


if __name__ == '__main__':
    main()
