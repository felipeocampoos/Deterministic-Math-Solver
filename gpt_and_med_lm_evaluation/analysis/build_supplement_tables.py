"""Every table the 4-page paper had to cut, emitted as LaTeX from the per-case
CSVs on main. Tables only, no prose, in the order the supplement uses them:

  S1  full ladders on all four families, per-arm mean and seed sd
  S2  blind Program-Solve levers on the covered 440 (vote, repair, both)
  S3  the syntax-lines ablation (E4 against E5) per family
  S4  the 250-word note-budget ablation for Extract-Solve and Reference
  S5  every paired gap with McNemar, permutation p, case and cluster CIs
  S6  abstention accounting per program arm
  S7  the calculators whose formula the blind arm misremembers on every seed
  S8  one worked case, the formula-given program against the blind program
  S9  the calculator audit tiers
  S10 the paired gaps on the audit's calculator subsets
  S11 accuracy by audit tier
  S12 correct, wrong answer and no valid answer by case set (review 2)
  S13 library-first fallback baselines with paired intervals (review 2)
  S14 the reproducibility ledger (review 2)
  S15 the failure audit
  S16 note budget and variable access, each held fixed in turn
  S17 the formula catalogue completeness audit
  S18 the two library-first fallbacks, Program-Solve against arithmetic (review 3)
  S19 agreement across the five seeds for the greedy arms (review 3)
  S25 Program-Solve against Open-book arithmetic on the two non-Qwen checkpoints (review 1)
  S26 formula-compliance: do open-book wrong answers cluster on the guideline value (review 1)
  S27 decomposing Blind Program-Solve's confound into formula-given and entities-given (review 1)
  S28 the Program-Solve vs Open-book gap by arithmetic complexity, low/medium/high (#164)
  S29 mediation by coding ability: valid-program rate, HumanEval/MBPP, the ran/not-ran
      decomposition and a leave-one-out check on the four-checkpoint correlations (#165)
  S30 Qwen2.5-Coder-7B-Instruct against base Qwen2.5-7B-Instruct: the controlled mechanism
      comparison, the difference-of-gaps test and the HumanEval/MBPP context (#170)
  S31 the three-way router's operating points and per-tier accuracy (#179)
  S32 minimum detectable effect at 80% power, ICC, design effect and effective n of the headline gaps (Program-Solve
      and Blind minus Open-book) for every checkpoint, whether the gap reaches the MDE, calculators needed for 5 pp (#168)

S28 reads analysis/complexity_moderation.py's CSV. S29 reads analysis/coding_mediation.py's
CSVs. S30 reads analysis/coder_vs_base.py's two CSVs, so run that first. S31 reads
analysis/router_three_way.py's two CSVs. S32 reads analysis/paper_paired_stats.py's CSV like S5.

Numbering collision resolved: #168's MDE/power table was originally also S29; it renumbered to
S32 (the next free slot after #196's S31/S31b) so both land without clobbering each other.
S5 reads analysis/paper_paired_stats.py's CSV, S6 and S7 read
analysis/program_solve_audit.py's, S10 and S11 analysis/calculator_audit.py's,
S12 to S14 and S18 analysis/review2_breakdown.py's, S15 analysis/failure_audit.py's, S16
analysis/note_budget_entity_none.py's and S19 analysis/seed_agreement.py's, so run those first.
S17 reads the checked-in analysis/formula_catalogue_audit.csv. S25 reads
analysis/paper_paired_stats.py's CSV like S5. S26 reads
analysis/formula_compliance_audit.py's CSV. S27 reads the per-case results CSVs under
output/experiments/medcalc_bench_decomp_ladder_{family}/{E1,E1E,E1F,E4}/ directly, the same
way S1 reads the rest of the ladder.

S6 and S12 are built from the one outcome taxonomy in analysis/outcome_taxonomy.py,
and main() asserts their per-arm totals agree before writing anything.

House style, applied through table(): one font size per table (footnotesize,
scriptsize only where the text width forces it), every table spans the text width
through tabular* with extracolsep fill, booktabs rules only, bold headers,
cmidrule for grouped headers, italic full-width group rows with addlinespace
between groups, numbers right-aligned, intervals as [a, b] with a thin space,
p-values to three decimals or <0.001, captions at most 50 words with no code in them.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/build_supplement_tables.py [out.tex]
"""
import glob, json, math, re, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formulate_failure_buckets import ARM_METHODS, assert_arm_config
import outcome_taxonomy as tax

# Columns recording what a run did, read with the scored rows so cell() can verify
# the arm a directory path claims against the run's own record (see PROVENANCE.md).
_CONFIG_COLS = ('entity_mode', 'program_open_book', 'open_book', 'formula_present', 'suppress_formula')
def _usecols(c):
    return c in ('id', 'seed', 'is_correct', 'run_id') or c in _CONFIG_COLS

FAMS = [('qwen', 'Qwen2.5-7B'), ('qwen32b', 'Qwen2.5-32B-AWQ'), ('mistral', 'Mistral-7B-v0.3'), ('phi35', 'Phi-3.5-mini')]
FAM_NAME = dict(FAMS)
ARMS = [('A1', 'Note only'), ('A2', 'Note only with gold variables'), ('A3', 'Open-book arithmetic'), ('A3b', 'Page without formula'),
        ('A5', 'Extract-Solve library'), ('AR', 'Extract-Solve library, recalled'), ('A6', 'Formulate-Solve tree'),
        ('E1', 'Blind Program-Solve'), ('E4', 'Program-Solve'), ('E5', 'Program-Solve + syntax'),
        ('E1V', 'Blind + vote'), ('E1R', 'Blind + repair'), ('E1RV', 'Blind + repair + vote'),
        ('A5_250word_ablation', 'Extract-Solve library, 250 words'), ('AR_250word_ablation', 'Extract-Solve library, recalled, 250 words')]


# Arms the paper's own map does not carry, because they predate it.
EXTRA_METHODS = {'A2': 'one_shot_cot', 'AR': 'medcalc_tool_router',
                  'E1E': 'medcalc_tool_program_solve', 'E1F': 'medcalc_tool_program_solve'}


def cell(fam, arm, leaf):
    base = arm.split('_')[0]
    method = ARM_METHODS.get(base) or EXTRA_METHODS.get(base, '')
    ps = [p for p in glob.glob(f'output/experiments/medcalc_bench_decomp_ladder_{fam}/{arm}/test/*/*/{method}/*/{leaf}/results_*.csv') if 'quarantine' not in p]
    if not ps:
        return None
    d = pd.concat([pd.read_csv(p, usecols=_usecols) for p in ps])
    assert_arm_config(d, arm, source=f'medcalc_bench_decomp_ladder_{fam}/{arm}')
    d = d.drop_duplicates(['seed', 'id'], keep='last')
    per = d.groupby('seed').is_correct.mean() * 100
    return dict(seeds=int(d.seed.nunique()), n=int(d.id.nunique()), mean=per.mean(), sd=(per.std(ddof=1) if len(per) > 1 else float('nan')))


def fmt(c):
    """Mean with the seed sd in small type (one decimal each); two decimals and a mark when there is one seed."""
    if c is None:
        return '--'
    if c['seeds'] > 1:
        return f'{c["mean"]:.1f}\\,{{\\tiny {c["sd"]:.1f}}}'
    return f'{c["mean"]:.2f}$^{{1}}$'


def ci(s):
    a, b = [x.strip() for x in str(s).strip('[]').split(',')]
    return f'$[{a},\\,{b}]$'


def pval(p):
    p = float(p)
    return '$<$0.001' if p < 0.001 else f'{p:.3f}'


def bold(*names):
    return [f'\\textbf{{{n}}}' for n in names]


def group(text, ncols):
    return f'\\multicolumn{{{ncols}}}{{@{{}}l}}{{\\emph{{{text}}}}} \\\\'


def rag(t):
    return '{\\raggedright ' + t + '\\par}'


ADD = '\\addlinespace'


MAX_CAPTION_WORDS = 50


def caption_words(text):
    """Words in a caption as a reader counts them: one per math span, command names not counted."""
    t = text.replace('\\_', '_').replace('{,}', ',')
    t = re.sub(r'\$[^$]*\$', ' X ', t)
    t = re.sub(r'\\[a-zA-Z]+\*?', ' ', t)
    t = re.sub(r'\\.', ' ', t)
    t = re.sub(r'[{}~]', ' ', t)
    return len([w for w in t.split() if re.search(r'[A-Za-z0-9]', w)])


def captions_in(tex):
    """(label, caption) for every \\caption{...} in a LaTeX string, braces balanced."""
    out, i = [], 0
    while True:
        i = tex.find('\\caption{', i)
        if i < 0:
            return out
        j, depth = i + len('\\caption{'), 1
        while depth:
            c = tex[j]
            if c == '\\':
                j += 2
                continue
            depth += (c == '{') - (c == '}')
            j += 1
        lab = re.search(r'\\label\{([^}]+)\}', tex[j:j + 200])
        out.append((lab.group(1) if lab else '?', tex[i + len('\\caption{'):j - 1]))
        i = j


def note_line(note):
    return f'\\par\\vspace{{2pt}}{{\\footnotesize\\raggedright\\emph{{Note.}} {note}\\par}}'


def table(caption, label, header, rows, align, size='\\footnotesize', colsep='4pt', pre=None, stretch=None):
    """rows: lists of cells, or raw lines (group rows, \\addlinespace). `caption` is a string of at most
    MAX_CAPTION_WORDS words, or (caption, note): the note is set under the table, outside the caption."""
    note = None
    if isinstance(caption, tuple):
        caption, note = caption
    n_words = caption_words(caption)
    if n_words > MAX_CAPTION_WORDS:
        raise ValueError(f'{label}: caption has {n_words} words, the limit is {MAX_CAPTION_WORDS}; move detail to the note')
    out = ['\\begin{table}[!htbp]', '\\centering', size, f'\\setlength{{\\tabcolsep}}{{{colsep}}}']
    if stretch:
        out.append(f'\\renewcommand{{\\arraystretch}}{{{stretch}}}')
    out += [f'\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}{align}@{{}}}}', '\\toprule']
    if pre:
        out += pre
    out += [' & '.join(header) + ' \\\\', '\\midrule']
    out += [r if isinstance(r, str) else ' & '.join(r) + ' \\\\' for r in rows]
    out += ['\\bottomrule', '\\end{tabular*}', f'\\caption{{{caption}}}', f'\\label{{{label}}}']
    if note:
        out.append(note_line(note))
    out += ['\\end{table}', '']
    return '\n'.join(out)


def grouped(items, ncols):
    """items: list of (group text, rows); italic group row, rows, \\addlinespace between groups."""
    rows = []
    for k, (text, body) in enumerate(items):
        if k:
            rows.append(ADD)
        rows.append(group(text, ncols))
        rows += body
    return rows


def s1():
    rows = []
    for arm, name in ARMS:
        cells = []
        for fam, _ in FAMS:
            c = cell(fam, arm, 'all') or cell(fam, arm, 'covered_all')
            cells.append(fmt(c) + ('$^{440}$' if c and c['n'] == 440 else ''))
        if set(cells) != {'--'}:
            rows.append([name] + cells)
    return table('Accuracy in percent on the MedCalc-Bench test split: mean over seeds, seed standard deviation in '
                 'small type. Unmarked cells are the full 1,100 cases; $^{440}$ marks the covered subset, $^{1}$ a '
                 'single seed.', 'tab:s1-ladders',
                 bold('Arm', *[n for _, n in FAMS]), rows, 'l' + 'r' * len(FAMS))


def s2():
    rows = []
    for arm, name in [('E1', 'Blind Program-Solve'), ('E1V', '+ vote'), ('E1R', '+ repair'), ('E1RV', '+ repair + vote')]:
        rows.append([name] + [fmt(cell(fam, arm, 'covered_all')) for fam, _ in FAMS])
    return table('Blind Program-Solve levers on the covered 440, where every family has data. Voting is over five '
                 'sampled programs; the repair turn shows the executor error back to the model once. Mean over '
                 'seeds, seed standard deviation in small type.', 'tab:s2-levers',
                 bold('Arm', *[n for _, n in FAMS]), rows, 'l' + 'r' * len(FAMS))


def s3():
    # Matched subset per family: the full 1,100 where both E4 and E5 have it, else the covered 440
    # for both rows, so a column never pairs a 1,100 cell with a 440 cell.
    leaves = {fam: ('all' if cell(fam, 'E5', 'all') else 'covered_all') for fam, _ in FAMS}
    rows = []
    for arm, name in [('E4', 'Program-Solve'), ('E5', 'Program-Solve + syntax')]:
        rows.append([name] + [fmt(cell(fam, arm, leaves[fam])) + ('$^{440}$' if leaves[fam] == 'covered_all' else '')
                              for fam, _ in FAMS])
    return table('The two generic Python lines name no calculator, formula or clinical quantity: variable names must '
                 'be valid identifiers, and the notes write dates as month/day/year. Each column pairs the two arms '
                 'on the same subset, the full 1,100 where both exist, else the covered 440 ($^{440}$).',
                 'tab:s3-syntax',
                 bold('Arm', *[n for _, n in FAMS]), rows, 'l' + 'r' * len(FAMS))


def s4():
    rows = []
    for arm, name in [('A5', 'Extract-Solve library, uncapped'), ('A5_250word_ablation', 'Extract-Solve library, 250 words'),
                      ('AR', 'Extract-Solve library, recalled, uncapped'), ('AR_250word_ablation', 'Extract-Solve library, recalled, 250 words')]:
        rows.append([name] + [fmt(cell(fam, arm, 'all')) for fam, _ in FAMS])
    return table('Note-budget ablation on the full 1,100. The extracting arms read the whole note by default, as the '
                 'program arms and Open-book arithmetic do; the ablation caps them at the 250 words Page without '
                 'formula reads. The one-shot note arms read 120. Table~\\ref{tab:s16-entitynone} moves note budget '
                 'and variable access separately.', 'tab:s4-notebudget',
                 bold('Arm', *[n for _, n in FAMS]), rows, 'l' + 'r' * len(FAMS))


NAMES = {'A1': 'Note only', 'A2': 'Note only with gold variables', 'A3': 'Open-book arithmetic', 'A3b': 'Page without formula', 'A4': 'Gold-Solve library', 'A5': 'Extract-Solve library', 'AR': 'Extract-Solve library, recalled', 'A6': 'Formulate-Solve tree', 'E1': 'Blind Program-Solve', 'E4': 'Program-Solve', 'E5': 'Program-Solve + syntax', 'E1V': 'Blind + vote', 'E1R': 'Blind + repair', 'E1RV': 'Blind + repair + vote', 'E1H': 'Blind + syntax', 'A5_250word_ablation': 'Extract-Solve library, 250 words', 'AR_250word_ablation': 'Extract-Solve library, recalled, 250 words'}


SHORT = {'A1': 'Note only', 'A3': 'Arith.', 'A3b': 'Page, no formula', 'A4': 'Gold lib.', 'A5': 'Extract lib.', 'AR': 'Recalled lib.', 'E1': 'Blind', 'E4': 'Prog.', 'E5': 'Prog.+syntax', 'E1V': 'Blind+vote', 'E1R': 'Blind+repair', 'E1RV': 'Blind+repair+vote', 'E1H': 'Blind+syntax'}


def by_family(d):
    """(family name, sub-frame) in FAMS order, families with rows only."""
    return [(FAM_NAME[f], d[d.family == f]) for f, _ in FAMS if (d.family == f).any()]


def s5(path='output/experiments/paper_paired_stats.csv'):
    d = pd.read_csv(path)
    items = []
    for fname, g in by_family(d):
        body = [[f'{SHORT.get(r.solver, r.solver)} $-$ {SHORT.get(r.reference, r.reference)}',
                 ('440' if r.leaf == 'covered_all' else '1,100'), f'{r.diff_pp:+.2f}', pval(r.perm_p), pval(r.holm_p),
                 ci(r.case95), ci(r.cluster95), f'{r.icc:.2f}', f'{int(r.n_eff)}'] for _, r in g.iterrows()]
        items.append((fname, body))
    return table('Every paired gap, solver minus reference. Prog.\\ is Program-Solve, Arith.\\ Open-book '
                 'arithmetic, Gold lib., Extract lib.\\ and Recalled lib.\\ the Gold-Solve, Extract-Solve and '
                 'recalled Extract-Solve libraries, Blind the blind program arm. Permutation $p$ is a sign-flip '
                 'test on seed-averaged per-case differences, Holm-adjusted within family; the cluster interval '
                 'resamples calculators.', 'tab:s5-paired',
                 bold('Gap', '$n$', 'pp', 'Perm.\\ $p$', 'Holm $p$', 'Case CI', 'Cluster CI', 'ICC', '$n_{\\mathrm{eff}}$'),
                 grouped(items, 9), 'lrrrrrrrr')


# ---- #168: the design's power, from paper_paired_stats.csv ----
POWER_FAMS = [('qwen', 'Qwen2.5-7B'), ('qwen32b', 'Qwen2.5-32B-AWQ'), ('mistral', 'Mistral-7B-v0.3'),
              ('phi35', 'Phi-3.5-mini'), ('qwencoder', 'Qwen2.5-Coder-7B'), ('llama', 'Llama-3.1-8B'),
              ('qwen72b', 'Qwen2.5-72B-AWQ'), ('medgemma27b', 'MedGemma-27B-text-it'), ('medgemma4b', 'MedGemma-4B-it')]
POWER_CONTRASTS = [('E4', 'A3'), ('E1', 'A3')]


def power_rows(path='output/experiments/paper_paired_stats.csv'):
    """One row per (family, headline contrast) on all 55 calculators, with `reaches` = |gap| >= the 80% cluster MDE."""
    d = pd.read_csv(path)
    d = d[d.leaf == 'all']
    rows = []
    for fam, name in POWER_FAMS:
        for solver, ref in POWER_CONTRASTS:
            g = d[(d.family == fam) & (d.solver == solver) & (d.reference == ref)]
            if len(g) != 1:
                continue
            r = g.iloc[0]
            # mde80_cluster is rounded to two decimals in the CSV; projections use the unrounded value
            # (2.80 x se_cluster) so they agree with prospective_power_targets.csv.
            mde80_exact = (MDE80_Z * float(r.se_cluster)) if ('se_cluster' in g.columns and pd.notna(r.se_cluster)) \
                else float(r.mde80_cluster)
            rows.append(dict(family=fam, name=name, solver=solver, reference=ref, n_calc=int(r.n_calc) if 'n_calc' in g.columns else None, diff_pp=float(r.diff_pp),
                             cluster95=r.cluster95, mde80=float(r.mde80_cluster), mde80_exact=mde80_exact, icc=float(r.icc),
                             design_effect=float(r.design_effect), n_eff=int(r.n_eff),
                             reaches=abs(float(r.diff_pp)) >= float(r.mde80_cluster)))
    return pd.DataFrame(rows)


POWER_TARGET_PP = 5.0
MDE80_Z = 1.959964 + 0.841621


def calcs_needed(n_calc: int, mde80: float, target: float = POWER_TARGET_PP) -> int:
    """Calculators for an 80% MDE of `target` pp at the observed 20 cases per calculator. The cluster SE of the
    mean gap scales as 1/sqrt(K) when calculators of the same kind are added, so K = n_calc (MDE80 / target)^2.
    Uses only paper_paired_stats.csv (its calculator-cluster MDE80), no variance-component model."""
    return int(math.ceil(n_calc * (mde80 / target) ** 2))


def s_power(path='output/experiments/paper_paired_stats.csv'):
    """Power of the headline gaps. The last column is `calcs_needed` for the E4 - A3 rows."""
    p = power_rows(path)
    items = []
    for fam, name in POWER_FAMS:
        g = p[p.family == fam]
        if g.empty:
            continue
        body = []
        for _, r in g.iterrows():
            extra = f'{calcs_needed(int(r.n_calc), r.mde80_exact):,}' if (r.solver == 'E4' and pd.notna(r.n_calc)) else '--'
            body.append([f'{SHORT.get(r.solver, r.solver)} $-$ {SHORT.get(r.reference, r.reference)}',
                         f'{r.diff_pp:+.2f}', ci(r.cluster95), f'{r.mde80:.2f}', 'yes' if r.reaches else 'no',
                         f'{r.icc:.2f}', f'{r.design_effect:.1f}', str(r.n_eff), extra])
        items.append((name, body))
    e4 = p[p.solver == 'E4']
    below = e4[~e4.reaches]
    hit = ', '.join(e4[e4.reaches].name) or 'none'
    lo = lambda c: float(str(c).strip('[]').split(',')[0])
    hi = lambda c: float(str(c).strip('[]').split(',')[1])
    sig_below = ', '.join(below[below.cluster95.map(lambda c: lo(c) > 0 or hi(c) < 0)].name)
    need = [calcs_needed(int(r.n_calc), r.mde80_exact) for r in e4.itertuples() if pd.notna(r.n_calc)]
    need_lo, need_hi = (min(need), max(need)) if need else (0, 0)
    sig_note = f' A gap whose cluster interval excludes 0 can still be below the MDE ({sig_below}).' if sig_below else ''
    short = ('Power of the headline gaps on the 55 calculators (1,100 cases, five seeds). MDE: 80\\% minimum detectable '
             'effect at two-sided $\\alpha=0.05$, 2.80 cluster standard errors. Reaches: whether $|$gap$|$ is at least '
             f'the MDE. Last column: calculators of 20 cases each needed for an MDE of {POWER_TARGET_PP:.0f}\\,pp.')
    note = (f'Calculator-cluster estimates from \\texttt{{paper\\_paired\\_stats.csv}} (Table~\\ref{{tab:s5-paired}} for '
           f'the first four checkpoints). Program-Solve minus Open-book arithmetic '
           f'is below the MDE in {len(below)} of {len(e4)} checkpoints (reached: {hit}); the MDE is '
           f'{e4.mde80.min():.1f} to {e4.mde80.max():.1f}\\,pp. Blind Program-Solve minus Open-book arithmetic is far '
           f'above it in all {int((p.solver == "E1").sum())} checkpoints that have that contrast. The ICC of the gap across calculators is '
           f'{e4.icc.min():.2f} to {e4.icc.max():.2f}, so the design effect is {e4.design_effect.min():.1f} to '
           f'{e4.design_effect.max():.1f} and the {int(e4.n_eff.min())} to {int(e4.n_eff.max())} effective '
           f'observations are set by the number of calculators, not of cases: more cases per calculator buy almost no '
           f'power, more calculators do: the last column is the number of calculators of the same kind, at 20 cases each, '
           f'for an 80\\% MDE of {POWER_TARGET_PP:.0f}\\,pp ($K = n_{{\\mathrm{{calc}}}}\\,(\\mathrm{{MDE}}/{POWER_TARGET_PP:.0f})^2$, '
           f'from the cluster MDE above), {need_lo:,} to {need_hi:,} for Program-Solve minus Open-book arithmetic.{sig_note} '
           f'The estimate for the RiskCalcs set in \\texttt{{prospective\\_power\\_measured.csv}} is for a different design '
           f'(one to three cases per calculator, variance components measured on RiskCalcs): 300 calculators at three '
           f'cases reach about 4.9\\,pp at 7B and 3.5\\,pp at 32B, so the two numbers answer different designs and are not '
           f'to be read against each other. '
           f'Below the MDE describes the design; it does not say the gap is absent.')
    return table((short, note), 'tab:s32-power',
                 bold('Gap', 'pp', 'Cluster CI', 'MDE', 'Reaches', 'ICC', 'DE', '$n_{\\mathrm{eff}}$', 'Calc.\\ for 5\\,pp'),
                 grouped(items, 9), 'lrrrrrrrr')


def s6(path='output/experiments/program_solve_audit/abstention.csv'):
    d = pd.read_csv(path)
    d = d[d.leaf == d.groupby(['family', 'arm']).leaf.transform('first')]
    items = []
    for fname, g in by_family(d):
        body = [[NAMES.get(r.arm, r.arm), ('Covered 440' if r.leaf == 'covered_all' else 'Full 1,100'), str(r.seeds),
                 str(int(r.generation_failure)), str(int(r.program_rejected)), str(int(r.program_error)),
                 str(int(r.program_timeout)), str(int(r.program_bad_return)), str(int(r.unparseable)),
                 f'{r.no_answer_pct:.1f}',
                 f'{r.acc_all:.2f}', f'{r.acc_computed:.2f}',
                 ('--' if pd.isna(r.acc_dates) else f'{r.acc_dates:.2f}')] for _, r in g.iterrows()]
        items.append((fname, body))
    pre = ['\\multicolumn{3}{c}{} & \\multicolumn{6}{c}{\\textbf{No valid answer, rows}} & \\multicolumn{1}{c}{} & \\multicolumn{3}{c}{\\textbf{Accuracy, \\%}} \\\\',
           '\\cmidrule(lr){4-9} \\cmidrule(lr){11-13}']
    return table('Outcome of every case-seed row of the program arms: no program written, sandbox rejection, raised '
                 'error, time-out, wrong return kind, or a value the scorer could not read. Counts pool the seeds '
                 'shown; None \\% is their share of rows. Att.: accuracy on attempted rows. Dates: the 60 date cases.',
                 'tab:s6-abstention',
                 bold('Arm', 'Set', 'Seeds', 'No prog.', 'Rejected', 'Raised', 'Time-out', 'Bad kind', 'Unread.', 'None \\%', 'All', 'Att.', 'Dates'),
                 grouped(items, 13), 'llrrrrrrrrrrr', size='\\scriptsize', colsep='1.8pt', pre=pre)


def s7(path='output/experiments/program_solve_audit/recall_audit.csv', top=6):
    d = pd.read_csv(path)
    d = d[(d.reference == 'E4') & d.deterministic & (d.ref_right >= 10)]
    d = d.sort_values('ref_right', ascending=False)
    items = []
    for fname, g in by_family(d):
        g = g.head(top)  # top rows per family, not top rows overall
        items.append((fname, [[r.calculator.replace('&', '\\&'), str(int(r.ref_right)), str(int(r.recall_fail)), f'{r.fail_rate:.0f}']
                              for _, r in g.iterrows()]))
    return table('Calculators the blind arm loses on every seed once the supplied formula and the gold variable list '
                 'are both removed, execution held fixed: case-seed pairs, five seeds, where the formula-given '
                 f'program is correct and the blind one is not. At least ten such pairs, top {top} per family.',
                 'tab:s7-recall',
                 bold('Calculator', 'Program right', 'Blind wrong', '\\%'), grouped(items, 4), 'lrrr')


S8_CASE = 'pmc-4641361-1:19'
# Plain-English readings of the two programs the builder picks (asserted below to be this case), one per row.
S8_TEXT = {
    'E5': 'Derives an ideal body weight of 52.8\\,kg from the height, finds the BMI of 25.2 is not below 25, and so '
          'puts the smaller of actual and ideal weight, 52.8\\,kg, into the Cockcroft-Gault equation with the female factor.',
    'E1': 'Derives an ideal body weight of 47.8\\,kg from the height in inches, finds the BMI of 25.2 is above 25, and '
          'on that branch keeps the actual weight, 61.0\\,kg, in the Cockcroft-Gault equation with the female factor.',
}


def s8():
    """One case, the same model, formula given against formula recalled."""
    def one(arm):
        p = sorted(glob.glob(f'output/experiments/medcalc_bench_decomp_ladder_qwen/{arm}/test/*/*/*/*/all/results_*_s42.csv'))[0]
        return pd.read_csv(p).set_index('id')
    e5, e1 = one('E5'), one('E1')
    both = e5.index.intersection(e1.index)
    pick = [i for i in both if e5.loc[i, 'is_correct'] and not e1.loc[i, 'is_correct']
            and 'Creatinine Clearance' in str(e5.loc[i, 'calculator_name'])]
    # The prose below describes one specific case; keep it as long as it still qualifies.
    assert S8_CASE in pick, f'{S8_CASE} no longer qualifies (candidates: {pick[:3]}); rewrite S8_TEXT'
    i = S8_CASE
    a, b = e5.loc[i], e1.loc[i]
    rows = [[rag('Formula, variables and syntax lines given'), rag(S8_TEXT['E5']), f'{float(a.parsed_prediction):.2f}', 'correct'],
            [rag('None of the three given'), rag(S8_TEXT['E1']), f'{float(b.parsed_prediction):.2f}', 'wrong']]
    return table(f'One case ({a.calculator_name}, seed 42, Qwen2.5-7B), gold {float(a.ground_truth_answer):.2f}. '
                 'The same model writes both programs and both implement Cockcroft-Gault. The upper row is given the '
                 'calculator name, its formula, the gold variable list and two generic Python lines; the lower row '
                 'none of them.', 'tab:s8-worked',
                 [rag(h) if k in (0, 1) else h for k, h in enumerate(bold('Condition', 'How the program set the weight', 'Answer', 'Scored'))],
                 rows, 'p{2.4cm}p{7.4cm}rl')


# ---- calculator audit (analysis/calculator_audit.csv and output/experiments/calculator_audit/) ----
# The audit is a preliminary, single-reviewer, literature-based pass. calculator_audit.py folds the six concern
# types into three groups: S = replaced_by_guideline, A = none_identified, C = every other concern.
TIER_NAME = {'A': 'no issue identified', 'C': 'other concern', 'S': 'replaced by guideline'}
CONCERN_ORDER = ['replaced_by_guideline', 'jurisdiction_dependent', 'use_specific_caveat', 'contested_coefficient',
                 'newer_version_exists', 'none_identified']
SUBSET_NAMES = ['all', 'not replaced', 'no issue identified']


def _esc(t):
    t = t.replace('&', '\\&').replace('%', '\\%').replace('_', '\\_').replace('>=', '$\\geq$').replace('<', '$<$')
    return re.sub(r'\^(?:\(([^)]*)\)|(\w+))', lambda m: '$^{' + (m.group(1) or m.group(2)) + '}$', t)


def s9(path='analysis/calculator_audit.csv'):
    d = pd.read_csv(path).fillna('')
    d['order'] = d.concern_type.map(CONCERN_ORDER.index)
    flagged = d[d.concern_type != 'none_identified'].sort_values(['order', 'calculator'])
    rows = []
    for _, r in flagged.iterrows():
        cite = ' \\cite{' + r.source_keys.replace(';', ',') + '}' if r.source_keys else ''
        body = _esc(r.guideline_body_jurisdiction_date).replace('/', '/\\allowbreak{}')
        concern = (f'\\emph{{{body}.}} ' if body else '') + _esc(r.concern) + cite
        rows.append([rag(_esc(r.calculator)), rag(_esc(r.benchmark_formula)),
                     rag(r.concern_type.replace('_', ' ') + '; ' + r.intended_use), rag(concern)])
    clean = d[d.concern_type == 'none_identified']
    counts = clean.groupby('intended_use', sort=False).size().sort_values(ascending=False)
    parts = [f'{_esc(use)} {n}' for use, n in counts.items()]
    rows.append(ADD)
    rows.append('\\multicolumn{4}{@{}p{\\linewidth}@{}}{\\emph{No issue identified (' + str(len(clean)) + '), by intended use:} '
                + ', '.join(parts) + '. Names in the audit file in the repository.} \\\\')
    return table(f'Preliminary single-annotator literature audit of the {len(d)} calculators: the {len(flagged)} with a '
                 f'concern, with formula, type and use, guideline body and date, concern and sources; the {len(clean)} '
                 'others counted by use. Gold answers are the calculator\'s own output, so a replaced formula still scores correct.',
                 'tab:s9-audit',
                 [rag(h) for h in bold('Calculator', 'Benchmark formula', 'Type; use', 'Body, jurisdiction, date; concern; sources')],
                 rows, 'p{2.1cm}p{2.9cm}p{1.8cm}p{6.5cm}', size='\\scriptsize', colsep='3pt', stretch='0.92')


def s10(path='output/experiments/calculator_audit/calculator_audit_gaps.csv'):
    d = pd.read_csv(path)
    items = []
    for (solver, ref, comp), g in d.groupby(['solver', 'reference', 'comparison'], sort=False):
        body = []
        for sub in SUBSET_NAMES:
            q = g[g.subset == sub]
            a = q[q.family == 'qwen'].iloc[0]; b = q[q.family == 'qwen32b'].iloc[0]
            body.append([f'\\hspace{{1em}}{sub}', str(int(a.n_calculators)), f'{a.diff_pp:+.2f}', ci(a.cluster95),
                         f'{b.diff_pp:+.2f}', ci(b.cluster95)])
        items.append((_esc(comp.replace(' - ', ' vs ')), body))
    n = {sub: int(d[d.subset == sub].n_calculators.iloc[0]) for sub in SUBSET_NAMES}
    pre = ['\\multicolumn{2}{c}{} & \\multicolumn{2}{c}{\\textbf{Qwen2.5-7B}} & \\multicolumn{2}{c}{\\textbf{Qwen2.5-32B-AWQ}} \\\\',
           '\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}']
    return table(f'Exploratory: the four paired gaps on three calculator sets from Table~\\ref{{tab:s9-audit}}: all '
                 f'{n["all"]}, {n["not replaced"]} not replaced by a guideline, {n["no issue identified"]} with no issue. '
                 'Percentage points, five seeds, calculator-cluster bootstrap; '
                 'Gold-Solve abstains outside its 440 cases.',
                 'tab:s10-audit-gaps',
                 bold('Calculator set', 'Calcs', 'pp', 'Cluster CI', 'pp', 'Cluster CI'),
                 grouped(items, 6), 'lrrrrr', pre=pre)


def s11(path='output/experiments/calculator_audit/calculator_audit_tiers.csv'):
    d = pd.read_csv(path)
    rows = []
    n_s = None
    for tier in ['S', 'C', 'A']:
        a = d[(d.family == 'qwen') & (d.tier == tier)].iloc[0]; b = d[(d.family == 'qwen32b') & (d.tier == tier)].iloc[0]
        if tier == 'S':
            n_s = int(a.n_calculators)
        rows.append([TIER_NAME[tier].capitalize(), str(int(a.n_calculators)), f'{a.A3_acc:.2f}', f'{a.E4_acc:.2f}', f'{a.E1_acc:.2f}',
                     f'{b.A3_acc:.2f}', f'{b.E4_acc:.2f}', f'{b.E1_acc:.2f}'])
    pre = ['\\multicolumn{2}{c}{} & \\multicolumn{3}{c}{\\textbf{Qwen2.5-7B}} & \\multicolumn{3}{c}{\\textbf{Qwen2.5-32B-AWQ}} \\\\',
           '\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}']
    return table('Exploratory: accuracy by audit group, full set, five seeds, for Open-book arithmetic (Arith.), '
                 'Program-Solve (Prog.) and Blind Program-Solve (Blind). Groups follow Table~\\ref{tab:s9-audit}: '
                 'replaced by a guideline, any other concern, and no issue identified. The replaced group is '
                 f'{n_s} calculators, so its numbers are indicative only.',
                 'tab:s11-audit-tiers',
                 bold('Group', 'Calcs', 'Arith.', 'Prog.', 'Blind', 'Arith.', 'Prog.', 'Blind'),
                 rows, 'lrrrrrrr', pre=pre)


# ---- review 2 (output/experiments/review2/, from analysis/review2_breakdown.py) ----
SETS = [('supported', 'Supported 440'), ('unsupported', 'Unsupported 660'), ('full', 'Full 1,100')]
HYBRID = {'H_gold_first': 'Gold-first, Program-Solve fallback', 'H_gold_first_arith': 'Gold-first, arithmetic fallback',
          'H_extract_first': 'Extract-first, Program-Solve fallback', 'H_extract_first_arith': 'Extract-first, arithmetic fallback'}


def s12(path='output/experiments/review2/breakdown.csv'):
    d = pd.read_csv(path)
    items = []
    for fam, fname in FAMS[:2]:
        body = []
        for arm in ['A3', 'A4', 'A5', 'E4', 'E5', 'E1']:
            cells = []
            for key, _ in SETS[:2]:
                r = d[(d.family == fam) & (d.arm == arm) & (d.case_set == key)].iloc[0]
                cells += [f'{r.correct_pct:.1f}', f'{r.wrong_pct:.1f}', f'{r.no_answer_pct:.1f}']
            r = d[(d.family == fam) & (d.arm == arm) & (d.case_set == 'full')].iloc[0]
            cells += [f'{r.correct_pct:.1f}', f'{r.wrong_pct:.1f}', f'{r.generation_pct:.1f}',
                      f'{r.execution_pct:.1f}', f'{r.unparseable_pct:.1f}']
            body.append([NAMES[arm]] + cells)
        items.append((fname, body))
    pre = ['\\multicolumn{1}{c}{} & \\multicolumn{3}{c}{\\textbf{Supported 440}} & '
           '\\multicolumn{3}{c}{\\textbf{Unsupported 660}} & \\multicolumn{5}{c}{\\textbf{Full 1,100}} \\\\',
           '\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-12}']
    return table('Outcome of every case-seed evaluation, in percent, by whether the case\'s calculator is one of the '
                 '22 the library implements. None is no valid answer; the full-set block splits it into no output, '
                 'an executor failure, and a returned value the scorer could not read. Five seeds pooled.',
                 'tab:s12-breakdown',
                 bold('Arm', 'Right', 'Wrong', 'None', 'Right', 'Wrong', 'None', 'Right', 'Wrong', 'No out.', 'Exec.', 'Unread.'),
                 grouped(items, 12), 'l' + 'r' * 11, size='\\scriptsize', colsep='3pt', pre=pre)


def s13(path='output/experiments/review2/hybrid_baselines.csv'):
    d = pd.read_csv(path)
    items = []
    for fam, fname in FAMS[:2]:
        for hyb, hname in HYBRID.items():
            g = d[(d.family == fam) & (d.hybrid == hyb)]
            body = [[NAMES.get(r.reference, r.reference), f'{r.ref_acc:.2f}', f'{r.diff_pp:+.2f}', ci(r.case95),
                     ci(r.cluster95), pval(r.perm_p)] for _, r in g.iterrows()]
            items.append((f'{fname}, {hname}, accuracy {g.acc.iloc[0]:.2f}', body))
    return table('Library-first baselines assembled per case and seed. Gold-first answers with the Gold-Solve '
                 'library on its 440 cases; Extract-first with the Extract-Solve library whenever it answers. Each '
                 'comes with a Program-Solve fallback and an Open-book arithmetic fallback for the rest. Full 1,100, '
                 'five seeds; gap is baseline minus reference.',
                 'tab:s13-hybrids',
                 bold('Reference', 'Acc.', 'Gap, pp', 'Case CI', 'Cluster CI', 'Perm.\\ $p$'),
                 grouped(items, 6), 'lrrrrr', size='\\scriptsize')


S14_PER_CHECKPOINT_PREFIXES = ('Model (', 'Checkpoint revision', 'Inference server', 'Precision',
                               'Formula catalogue', 'torch and transformers')


def _by_value(names_values, sep='\\newline '):
    """'value' when every checkpoint shares it, else one 'names: value' entry per distinct value."""
    groups = {}
    for name, value in names_values:
        groups.setdefault(value, []).append(name)
    if len(groups) == 1:
        return _esc(next(iter(groups)))
    return sep.join(f'{", ".join(ns)}: ' + _esc(v).replace('/', '/\\allowbreak ') for v, ns in groups.items())


def s14(path='output/experiments/review2/settings.csv', ledger='output/experiments/reproducibility_ledger.csv'):
    """Run settings for every checkpoint. Per-checkpoint rows come from reproducibility_ledger.csv (every run
    manifest plus the Hugging Face cache snapshot, analysis/build_reproducibility_ledger.py); protocol rows,
    which define an arm rather than a checkpoint, come from review2/settings.csv."""
    d = pd.read_csv(path)
    fams = [f for f, _ in FAMS]
    led = pd.read_csv(ledger)
    nv = lambda col: [(r['name'], str(r[col])) for _, r in led.iterrows()]
    ckpt_rows = [
        ['Model (Hugging Face id, served by vLLM)', _by_value(nv('model_id'))],
        ['Checkpoint revision, Hugging Face cache snapshot (first 12 characters)',
         _by_value([(n, v[:12]) for n, v in nv('hf_snapshot_sha')], sep='; ')],
        ['Precision under vLLM --dtype auto', _by_value(nv('precision'))],
        ['Inference server, vLLM version recorded (earlier runs predate the field)', _by_value(nv('vllm_versions'))],
        ['Run manifests (code commits recorded)',
         _by_value([(r['name'], f"{int(r.n_manifests)} ({int(r.n_commits)})") for _, r in led.iterrows()], sep='; ')],
        ['Client torch / transformers versions',
         _by_value([(r['name'], f"{r.torch_versions} / {r.transformers_versions}") for _, r in led.iterrows()])],
        ['Output-token caps recorded: note-reading; extraction; program arms',
         _by_value([(r['name'], f"{r.max_tokens}; {r.tool_extraction_max_tokens}; {r.tool_program_max_tokens}")
                    for _, r in led.iterrows()])],
        ['Seeds', _by_value(nv('seeds'))],
    ]
    rows = []
    for _, r in d.iterrows():
        setting = str(r.setting)
        if setting.startswith(S14_PER_CHECKPOINT_PREFIXES) or setting == 'Seeds':
            continue
        vals = [str(r[f]) for f in fams]
        if len(set(vals)) == 1:
            value = _esc(vals[0])
        else:
            value = '\\newline '.join(f'{n}: ' + _esc(v).replace('/', '/\\allowbreak ') for (_, n), v in zip(FAMS, vals))
        rows.append((setting.startswith('Executor'), [rag(_esc(setting)), rag(value)]))
    run_rows = [[rag(_esc(s)), rag(v)] for s, v in ckpt_rows] + [r for ex, r in rows if not ex]
    exec_rows = [r for ex, r in rows if ex]
    t1 = table(('Reproducibility ledger, run settings, for the ten checkpoints and Qwen2-7B. The first eight rows '
                'are read from every committed run manifest and the Hugging Face cache snapshot served; the rest '
                'define the arms. Every arm makes one OpenAI-compatible chat request per turn, setting only '
                'temperature and the output-token cap.',
                'Per-checkpoint rows, with full snapshot SHAs and commit lists, are in '
                '\\texttt{reproducibility\\_ledger.csv}; a value no manifest recorded is marked not recorded. The '
                'arm rows are the run settings of the four first checkpoints and hold for every checkpoint that ran '
                'the arm, except the gpt-oss-120b output-token caps, which its own ledger row lists.'),
               'tab:s14-settings',
               [rag(h) for h in bold('Setting', 'Value')], run_rows, 'p{4.2cm}p{9.4cm}',
               size='\\scriptsize', colsep='3pt', stretch='0.80')
    t2 = table('Reproducibility ledger, executor limits. The executor runs each program in a fresh isolated '
               'interpreter process under the caps and allow-lists listed; only the return value is read.',
               'tab:s14b-executor',
               [rag(h) for h in bold('Setting', 'Value')], exec_rows, 'p{5.4cm}p{8.2cm}', size='\\scriptsize')
    return t1 + '\n' + t2

def reconcile(abstention='output/experiments/program_solve_audit/abstention.csv',
              breakdown='output/experiments/review2/breakdown.csv'):
    """S6 and S12 read the same outcome records, so every taxonomy count they
    share must be identical. Checked before either table is written, so a
    regenerated CSV that drifts fails the build rather than the review."""
    ab = pd.read_csv(abstention); ab = ab[ab.leaf == 'all']
    bd = pd.read_csv(breakdown); bd = bd[bd.case_set == 'full']
    n = tax.assert_reconciles(ab, bd)
    print(f'S6 and S12 agree on all outcome totals for {n} family-arm rows')
    return n


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/supplement_tables.tex')
    head = ['% Float pages stack their tables from the top; the slack goes below the last one.',
            '\\makeatletter', '\\setlength{\\@fptop}{0pt}', '\\setlength{\\@fpsep}{10pt plus 2pt}',
            '\\setlength{\\@fpbot}{0pt plus 1fil}', '\\makeatother', '']
    reconcile()
    parts = [s1(), s2(), s3(), s4(), s5(), s6(), s7(), s8(), s9(), s10(), s11(), s12(), s13(), s14(), s15(), s16(),
             s17(), s18(), s19(), s25(), s26(), s27(), s28(), s29(), s30(), s31(), s32()]
    text = '\n'.join(head + parts)
    long = [(lab, caption_words(c)) for lab, c in captions_in(text) if caption_words(c) > MAX_CAPTION_WORDS]
    if long:
        raise ValueError(f'captions over {MAX_CAPTION_WORDS} words: {long}')
    out.write_text(text)
    print(f'wrote {out} ({len(out.read_text().splitlines())} lines)')


# ---- review 3: fallback contrast (analysis/review2_breakdown.py) and seed agreement (analysis/seed_agreement.py) ----
def s18(path='output/experiments/review2/fallback_diffs.csv'):
    d = pd.read_csv(path)
    items = []
    for fname, g in by_family(d):
        body = [[HYBRID[r.baseline].split(',')[0], f'{r.library_share:.1f}', f'{r.program_acc:.2f}',
                 f'{r.arithmetic_acc:.2f}', f'{r.diff_pp:+.2f}', ci(r.case95), ci(r.cluster95), pval(r.perm_p)]
                for _, r in g.iterrows()]
        items.append((fname, body))
    return table('The same library-first baseline with each fallback, on the same cases and seeds: Program-Solve '
                 'minus Open-book arithmetic. Library share is the percentage of case-seed rows the library answers; '
                 'the fallback answers the rest. Full 1,100, five seeds, intervals as in '
                 'Table~\\ref{tab:s5-paired}.', 'tab:s18-fallbacks',
                 bold('Baseline', 'Library \\%', 'Program', 'Arith.', 'Gap, pp', 'Case CI', 'Cluster CI', 'Perm.\\ $p$'),
                 grouped(items, 8), 'lrrrrrrr')


SEED_ARMS = ['A1', 'A2', 'A3', 'A5', 'E1', 'E4', 'E5']


def s19(path='output/experiments/seed_agreement.csv'):
    d = pd.read_csv(path)
    items = []
    for fname, g in by_family(d):
        g = g.set_index('arm')
        body = []
        for arm in SEED_ARMS:
            if arm not in g.index:
                continue
            r = g.loc[arm]
            mark = '$^{\\dagger}$' if r.worked_example.startswith('changes') else ''
            body.append([NAMES[arm] + mark, f'{r.acc_mean:.2f}', f'{r.acc_seed_sd:.2f}', f'{r.identical_pct:.1f}',
                         f'{r.pairwise_pct:.1f}', f'{r.always_right_pct:.1f}', f'{r.always_wrong_pct:.1f}'])
        items.append((fname, body))
    return table('The five seeds fix the case order, the checkpoint name and, in the marked arms, the worked '
                 'example; no seed reaches the server and every arm here decodes greedily. Agree: cases all five '
                 'seeds score alike. Pairwise: mean over the ten seed pairs. Right, wrong: unanimous cases.',
                 'tab:s19-seeds',
                 bold('Arm', 'Acc.', 'Seed sd', 'Agree, \\%', 'Pairwise, \\%', 'Right, \\%', 'Wrong, \\%'),
                 grouped(items, 7), 'lrrrrrr')


# ---- review 1: the two non-Qwen checkpoints, formula compliance, and the formula/variable decomposition ----
def s25(path='output/experiments/paper_paired_stats.csv'):
    d = pd.read_csv(path)
    d = d[(d.solver == 'E4') & (d.reference == 'A3') & (d.leaf == 'all') & d.family.isin(['mistral', 'phi35'])]
    rows = [[FAM_NAME[r.family], f'{r.solver_acc:.2f}', f'{r.ref_acc:.2f}', f'{r.diff_pp:+.2f}', pval(r.holm_p)]
            for _, r in d.iterrows()]
    return table('Program-Solve (formula given, whole note) against Open-book arithmetic, full 1{,}100 cases, five '
                 'seeds, for the two exploratory checkpoints outside the Qwen family (\\S\\ref{sec:formula-access}, \\emph{Other '
                 'families}). Permutation $p$, Holm-adjusted within family, as in Table~\\ref{tab:s5-paired}.',
                 'tab:s-other-checkpoints',
                 bold('Checkpoint', 'Code, full', 'Arithmetic, full', 'Gap (pp)', 'Holm $p$'),
                 rows, 'lrrrr')


def s26(mdrd_path='output/experiments/formula_compliance/mdrd_wrong_answer_matches.csv',
        ctrl_path='output/experiments/formula_compliance/control_accuracy.csv'):
    d = pd.read_csv(mdrd_path)
    d = d[d.arm == 'A3'].set_index('family')
    fams = [f for f, _ in FAMS if f in d.index]
    match_rows = [('within 5\\% of CKD-EPI 2021 (current guideline)', 'match_ckd_epi_2021'),
                  ('within 5\\% of CKD-EPI 2009', 'match_ckd_epi_2009'),
                  ('within 5\\% of MDRD, original 186 constant', 'match_mdrd_186_constant'),
                  ('within 5\\% of MDRD, 1.212 applied, patient not recorded as Black', 'match_mdrd_race_coef_applied_not_black'),
                  ('within 5\\% of MDRD, sex coefficient dropped', 'match_mdrd_no_sex_coef')]
    rows = [['Wrong answers, of 100 case-seed rows'] + [str(int(d.loc[f, 'wrong_with_number'])) for f in fams]]
    for label, col in match_rows:
        rows.append([f'\\hspace{{1em}}{label}'] + [str(int(d.loc[f, col])) for f in fams])
    rows.append(['\\hspace{1em}wrong answer over gold, median [IQR]'] +
                [f'{d.loc[f].wrong_pred_over_gold_median:.2f} [{d.loc[f].wrong_pred_over_gold_q25:.2f},\\,'
                 f'{d.loc[f].wrong_pred_over_gold_q75:.2f}]' for f in fams])
    rows.append(ADD)
    rows.append('\\multicolumn{' + str(1 + len(fams)) + '}{@{}l}{\\emph{Accuracy, Open-book arithmetic / '
                'Program-Solve, \\%}} \\\\')
    ctrl = pd.read_csv(ctrl_path)
    calcs = [('CKD-EPI 2021 (no issue; formula is current)', 'CKD-EPI Equations for Glomerular Filtration Rate'),
             ('MDRD GFR Equation', 'MDRD GFR Equation'),
             ('Framingham hard CHD', 'Framingham Risk Score for Hard Coronary Heart Disease'),
             ('MELD Na', 'MELD Na (UNOS/OPTN)'),
             ('SIRS Criteria', 'SIRS Criteria')]
    for label, calc in calcs:
        cell = []
        for f in fams:
            a3 = ctrl[(ctrl.family == f) & (ctrl.arm == 'A3') & (ctrl.calculator == calc)].accuracy.iloc[0]
            e4 = ctrl[(ctrl.family == f) & (ctrl.arm == 'E4') & (ctrl.calculator == calc)].accuracy.iloc[0]
            cell.append(f'{int(a3)} / {int(e4)}')
        rows.append([f'\\hspace{{1em}}{label}'] + cell)
    return table(("Do Open-book arithmetic's wrong answers on MDRD land on another formula's value? Each wrong "
                  "answer is tested against each candidate at the benchmark's $\\pm5\\%$ tolerance, five seeds "
                  'pooled. Lower block: the control, CKD-EPI 2021, whose supplied formula is the current guideline.',
                  'MDRD GFR Equation is the one of the four calculators the audit marks replaced by a current '
                  'guideline whose replacement, CKD-EPI 2021, needs only MDRD\'s own inputs (age, sex, serum '
                  "creatinine); the benchmark's MDRD (175, IDMS) reproduces all 100 gold values. Framingham, MELD Na "
                  'and SIRS replacements need inputs the gold variables do not carry and are not tested. Formula '
                  'compliance predicts no arithmetic deficit on the control. Script: '
                  '\\texttt{analysis/formula\\_compliance\\_audit.py}.'),
                 'tab:s-formula-compliance',
                 bold('MDRD GFR Equation, Open-book arithmetic', *[FAM_NAME[f] for f in fams]),
                 rows, 'l' + 'r' * len(fams))


def s27():
    fams = [('qwen', 'Qwen2.5-7B'), ('qwen32b', 'Qwen2.5-32B-AWQ')]
    arms = [('E1', 'Neither (Blind Program-Solve)'), ('E1E', 'Variables given, formula recalled (E1E)'),
            ('E1F', 'Formula given, variables extracted (E1F)'), ('E4', 'Both given (Program-Solve)')]
    rows = []
    for arm, name in arms:
        row = [name]
        for fam, _ in fams:
            c = cell(fam, arm, 'all')
            row += [f'{c["mean"]:.2f}', f'{c["sd"]:.2f}']
        rows.append(row)
    return table(('Decomposing Blind Program-Solve: arms E1E and E1F each give one of the two inputs Program-Solve '
                  'gives and Blind Program-Solve withholds, separating formula-recall failure from '
                  'variable-extraction failure. Full 1{,}100 cases, five seeds; sd is the seed standard deviation.',
                  'See \\S\\ref{sec:formula-access}, \\emph{Removing formula and gold-variable access}. Same protocol as Program-Solve and '
                  'Blind Program-Solve (Appendix~\\ref{sec:protocols}) with \\texttt{--program-formula-given} or '
                  '\\texttt{--program-entities-given} in place of \\texttt{--program-open-book}. One seed (7B, '
                  'formula-given) hit a transient NFS dataset-cache race on first launch and was rerun from a clean '
                  'state; the other 19 cells ran once.'),
                 'tab:s-formula-var-decomp',
                 bold('Condition', 'Mean', 'sd', 'Mean', 'sd'), rows, 'lrrrr',
                 pre=['& \\multicolumn{2}{c}{\\textbf{Qwen2.5-7B}} & \\multicolumn{2}{c}{\\textbf{Qwen2.5-32B-AWQ}} \\\\'])


# ---- failure audit (analysis/failure_audit.py, output/experiments/failure_audit/) ----
def s15(root='output/experiments/failure_audit'):
    """Why Program-Solve still fails with the formula and the gold variables given, on the
    corrected runs: the mechanical category per checkpoint and set, then the annotated sample."""
    pop = pd.read_csv(f'{root}/population_counts.csv')
    pop = pop[pop.arm == 'E4']
    cat = pd.read_csv(f'{root}/category_counts.csv')
    outcomes = ['needs reading', 'invalid code', 'execution failure', 'answer-format failure', 'correct']
    ck = [('Qwen2.5-7B', 'Qwen2.5-7B'), ('Qwen2.5-32B-AWQ', 'Qwen2.5-32B-AWQ')]
    sets = {'supported': 'Supported 440', 'unsupported': 'Unsupported 660'}
    ncol = 2 + len(outcomes)
    top = []
    for k, (name, short) in enumerate(ck):
        if k:
            top.append(ADD)
        top.append(group(short, ncol))
        for st in ['supported', 'unsupported']:
            q = pop[(pop.checkpoint == name) & (pop.set == st)].set_index('category')['count']
            rows_n = int(pop[(pop.checkpoint == name) & (pop.set == st)].denominator.iloc[0])
            top.append([sets[st], f'{rows_n:,}'] + [f'{int(q.get(o, 0)):,}' for o in outcomes])
    read_names = [('incorrect formula translation', 'Incorrect formula translation'),
                  ('wrong variables or units', 'Wrong variables or units'),
                  ('wrong branch', 'Wrong branch')]
    err_names = [('invalid code', 'Invalid code'), ('execution failure', 'Execution failure')]

    def cellc(name, stratum, key):
        q = cat[(cat.checkpoint == name) & (cat.stratum == stratum) & (cat.category == key)]
        if not len(q):
            return '0'
        n, u = int(q['count'].iloc[0]), int(q.uncertain.iloc[0])
        return f'{n}' + (f' ({u})' if u else '')

    def n_of(name, stratum):
        q = cat[(cat.checkpoint == name) & (cat.stratum == stratum)]
        return int(q.sample_size.iloc[0]) if len(q) else 0

    def thin(name, stratum='needs_reading'):
        q = cat[(cat.checkpoint == name) & (cat.stratum == stratum)]
        return str(int(q.formula_underspecified.sum())) if len(q) else '0'

    pre = [f'\\multicolumn{{2}}{{c}}{{}} & \\multicolumn{{{len(outcomes)}}}{{c}}{{\\textbf{{Category, case-seed rows}}}} \\\\',
           f'\\cmidrule(lr){{3-{ncol}}}']
    t1 = table('Why Program-Solve still fails when the formula and gold variables are given, audited on the '
               'corrected runs, five seeds: every case-seed row by category. Supported means the 440 library cases.',
               'tab:s15-failure-audit',
               bold('Set', 'Rows', 'Needs reading', 'Invalid code', 'Execution failure', 'Answer-format failure', 'Correct'),
               top, 'lr' + 'r' * len(outcomes), size='\\scriptsize', pre=pre)
    bottom = [['Needs reading, sampled rows', str(n_of(ck[0][0], 'needs_reading')), str(n_of(ck[1][0], 'needs_reading'))]]
    bottom += [[f'\\hspace{{1em}}{lab}'] + [cellc(name, 'needs_reading', key) for name, _ in ck] for key, lab in read_names]
    bottom.append(['\\hspace{1em}\\emph{of which the supplied formula was underspecified}'] + [thin(name) for name, _ in ck])
    bottom.append(ADD)
    bottom.append(['Invalid code or execution failure, sampled rows', str(n_of(ck[0][0], 'error')), str(n_of(ck[1][0], 'error'))])
    bottom += [[f'\\hspace{{1em}}{lab}'] + [cellc(name, 'error', key) for name, _ in ck] for key, lab in err_names]
    sr_agree, sr_n = second_reader_agreement()
    t2 = table(('The annotated sample behind the failure audit: a hash-drawn stratified sample of the rows that '
                'needed reading and of the error rows, one primary category per row, with the nine uncertain rows '
                f'adjudicated by a second reader ({sr_agree}/{sr_n} primary-category agreement).',
                f'Nine uncertain rows (seven cases) went to a second reader, who agreed on {sr_agree} of {sr_n}, moved one 7B '
                'Glasgow Coma Scale row from wrong variables or units to wrong branch, and flagged seven 32B Centor '
                'and FeverPAIN rows whose supplied formula omits the rule scoring unmentioned cough as absent.'), 'tab:s15b-failure-sample',
               bold('Annotated category', ck[0][1], ck[1][1]), bottom, 'lrr', size='\\footnotesize')
    return t1 + '\n' + t2

def second_reader_agreement() -> tuple[int, int]:
    """Primary-category agreement of the #151 second reader (Sahil, annotation/failure_audit_second_reader/
    second_reader_Sahil.csv) with the first reader's key, and a check that the committed annotations carry the
    second reader's categories and underspecified flags."""
    base = Path(__file__).resolve().parents[1]
    key = pd.read_csv(base / 'annotation/failure_audit_second_reader/first_reader_key.csv', dtype=str)
    second = pd.read_csv(base / 'annotation/failure_audit_second_reader/second_reader_Sahil.csv', dtype=str)
    ann = pd.read_csv(base / 'analysis/failure_audit_annotations.csv', dtype=str)
    both = key.merge(second, on=['item', 'family', 'id', 'seed'], validate='one_to_one')
    if len(both) != len(key):
        raise ValueError('second reader and first-reader key list different rows')
    final = both.merge(ann, on=['family', 'id', 'seed'], how='left')
    if (final.category != final.second_reader_category).any() or \
            (final.formula_underspecified_y != final.formula_underspecified_x).any():
        raise ValueError('committed annotations do not match the second reader')
    return int((both.first_reader_category == both.second_reader_category).sum()), len(both)


# ---- note budget and variable access (analysis/note_budget_entity_none.py, output/experiments/note_budget/) ----
ENTITY_GAPS = {
    'gold250_minus_none250': ('budget', 'Gold variables vs none, 250 words'),
    'none250_minus_none120': ('access', '250 vs 120 words, no variables'),
    'a3_minus_none250': ('none', 'Open-book arithmetic, whole note, vs 250-word one-shot, no variables'),
}


def s16(path='output/experiments/note_budget/entity_none.csv'):
    d = pd.read_csv(path)
    items = []
    for fname, g in by_family(d):
        body = []
        for key, (fixed, name) in ENTITY_GAPS.items():
            r = g[g.comparison == key]
            if r.empty:
                continue
            r = r.iloc[0]
            body.append([fixed, rag(name), f'{r.acc_a:.2f}', f'{r.acc_b:.2f}', f'{r.diff_pp:+.2f}', ci(r.case95), ci(r.cluster95), pval(r.perm_p)])
        items.append((fname, body))
    pre = ['\\multicolumn{2}{c}{} & \\multicolumn{3}{c}{\\textbf{Accuracy \\%, gap pp}} & \\multicolumn{3}{c}{} \\\\',
           '\\cmidrule(lr){3-5}']
    return table(('Note budget and variable access. In each block, rows one and two move one factor and row three '
                  'both; gap is left minus right. Full 1,100, five seeds; intervals as in Table~\\ref{tab:s5-paired}.',
                  'Note only reads 120 or 250 words, with or without gold variables; the third row of each block '
                  'sets Open-book arithmetic, which always reads the whole note, against the 250-word one-shot arm '
                  'without gold variables.'),
                 'tab:s16-entitynone',
                 [rag(h) if k == 1 else h for k, h in enumerate(
                     bold('Held fixed', 'Comparison', 'Left', 'Right', 'Gap', 'Case CI', 'Cluster CI', 'Perm.\\ $p$'))],
                 grouped(items, 8), 'lp{4.6cm}rrrrrr', size='\\scriptsize', colsep='3pt', pre=pre)


# ---- formula catalogue completeness (analysis/formula_catalogue_audit.csv) ----
def s17(path='analysis/formula_catalogue_audit.csv'):
    """Every supplied formula text read against the benchmark's own worked solutions:
    the ones that omitted or misstated a constant, unit, branch or convention, and the repair."""
    d = pd.read_csv(path).fillna('')
    kept = d[d.status_before == 'complete']
    def rows_of(sub):
        return [[rag(_esc(r.calculator)), rag(_esc(r.missing_or_wrong)), rag(_esc(r.change_made))] for _, r in sub.iterrows()]
    wrong = d[d.status_before == 'wrong'].sort_values('calculator')
    incomplete = d[d.status_before == 'incomplete'].sort_values('calculator')
    t1 = table(f'Completeness audit of the {len(d)} supplied formula texts against the benchmark\'s own worked '
               f'solutions, part one: the {len(wrong)} texts that could not reproduce the benchmark\'s number, and the '
               'repair. Clinical appropriateness is audited separately.', 'tab:s17-catalogue',
               [rag(h) for h in bold('Calculator', 'What was wrong', 'What changed')],
               rows_of(wrong), 'p{2.5cm}p{5.4cm}p{5.1cm}', colsep='3pt', stretch='0.9')
    rows = rows_of(incomplete)
    rows.append(ADD)
    rows.append('\\multicolumn{3}{@{}p{\\linewidth}@{}}{\\emph{Already reproduced the benchmark (' + str(len(kept))
                + '):} unchanged, so the committed prompts are untouched. Names in the audit file.} \\\\')
    t2 = table(f'Completeness audit, part two: the {len(incomplete)} texts that omitted a constant, unit, branch or '
               f'convention the benchmark applies, and the repair; the {len(kept)} already complete are unchanged.',
               'tab:s17b-catalogue-incomplete',
               [rag(h) for h in bold('Calculator', 'What was missing', 'What changed')],
               rows, 'p{2.5cm}p{5.4cm}p{5.1cm}', colsep='3pt', stretch='0.9')
    return t1 + '\n' + t2


def s28(path='output/experiments/complexity_moderation/complexity_gap.csv'):
    d = pd.read_csv(path)
    tiers = [('all', 'All calculators'), ('low', 'Low'), ('medium', 'Medium'), ('high', 'High')]
    items = []
    for fam, name in FAMS:
        g = d[d.family == fam].set_index('tier')
        body = [[f'\\hspace{{1em}}{label}', str(int(g.loc[t].n_calculators)), f'{g.loc[t].solver_acc:.2f}',
                 f'{g.loc[t].ref_acc:.2f}', f'{g.loc[t].diff_pp:+.2f}', ci(g.loc[t].cluster95)]
                for t, label in tiers if t in g.index]
        items.append((name, body))
    return table(('Exploratory: Program-Solve minus Open-book arithmetic (formula and gold variables given) by the '
                  'arithmetic-complexity stratum of the calculator. Full 1{,}100 cases, five seeds, percentage points, '
                  'calculator-cluster bootstrap. The all-calculators row is the headline gap of Table~\\ref{tab:gaps}.',
                  'Strata follow the paper\'s complexity tags and hold few calculators (the high stratum has eight), '
                  'so each interval is wide.'),
                 'tab:s28-complexity',
                 bold('Complexity stratum', 'Calcs', 'Program-Solve', 'Open-book', 'Gap (pp)', 'Cluster CI'),
                 grouped(items, 6), 'lrrrrr')


def s29(path='output/experiments/coding_mediation/coding_mediation.csv',
        corr_path='output/experiments/coding_mediation/coding_correlation.csv',
        loo_path='output/experiments/coding_mediation/coding_correlation_loo.csv'):
    d = pd.read_csv(path).set_index('family')
    rho = pd.read_csv(corr_path).set_index('mediator').spearman
    loo = pd.read_csv(loo_path)
    pearson_range = loo.groupby('mediator').pearson.agg(['min', 'max'])
    rows = [[name, f'{d.loc[f].valid_program_rate:.1f}', f'{d.loc[f].humaneval:.1f}', f'{d.loc[f].mbpp:.1f}',
             f'{d.loc[f].gap_pp:+.2f}', f'{d.loc[f].term_ran_pp:+.2f}', f'{d.loc[f].term_not_ran_pp:+.2f}',
             f'{d.loc[f].gap_when_ran_pp:+.2f}', ci(d.loc[f].gap_when_ran_cluster95)]
            for f, name in FAMS]
    return table(('Exploratory: is the Program-Solve advantage carried by writing code that runs? Per checkpoint: share '
                  'of rows where the program ran, public HumanEval and MBPP scores, and the Program-Solve minus '
                  'Open-book gap split into rows where the program ran and rows where it did not.',
                  'Valid \\% is executor status computed. HumanEval and MBPP sources are in the repository (Qwen from its '
                  'own release, Mistral and Phi from the Phi-3.5 model card, so two evaluation harnesses). Ran and Not '
                  'ran sum to the gap; the last two columns are the gap on the rows where the program ran, with a '
                  'calculator-cluster interval. Across four checkpoints the Spearman correlation of the gap with valid-program rate, '
                 f'HumanEval and MBPP is {rho.valid_program_rate:.2f}, {rho.humaneval:.2f} and {rho.mbpp:.2f}; with n=4 '
                 'no exact p-value can fall below 0.083, so this is descriptive. The valid-program-rate correlation is '
                 'partly mechanical (the gap\'s not-ran term is a function of 1 minus that rate); HumanEval and MBPP are '
                 'the non-circular mediators. Leave-one-out (dropping each checkpoint in turn, Pearson on the remaining '
                 f"three) ranges {pearson_range.loc['valid_program_rate','min']:.2f}-{pearson_range.loc['valid_program_rate','max']:.2f} "
                 f"for valid-program rate, {pearson_range.loc['humaneval','min']:.2f}-{pearson_range.loc['humaneval','max']:.2f} for "
                 f"HumanEval and {pearson_range.loc['mbpp','min']:.2f}-{pearson_range.loc['mbpp','max']:.2f} for MBPP, with Mistral "
                 'the point whose removal moves every correlation most, so these are not three independent confirmations. Rows where '
                 'a program fails are not a random subset, so the conditional gap is not a clean causal estimate.'),
                 'tab:s29-coding-mediation',
                 bold('Checkpoint', 'Valid \\%', 'HumanEval', 'MBPP', 'Gap', 'Ran', 'Not ran', 'Gap when ran', 'Cluster CI'),
                 rows, 'lrrrrrrrr', size='\\scriptsize', colsep='3pt')


# ---- #170: Qwen2.5-Coder-7B-Instruct against base, the controlled mechanism comparison ----
def s30(gap_path='output/experiments/coder_vs_base/coder_vs_base.csv',
        bench_path='output/experiments/coder_vs_base/coding_benchmarks.csv'):
    """The pre-registered prediction was that the code-specialised checkpoint would run more
    reliable programs; it instead has a worse Open-book arithmetic baseline, so its Program-Solve
    gap is bigger for a different reason than predicted."""
    gaps = pd.read_csv(gap_path)
    rows = [[rag(_esc(r.contrast)), f'{r.diff_pp:+.2f}', ci(r.cluster95)] for _, r in gaps.iterrows()]
    t1 = table('Qwen2.5-Coder-7B-Instruct against the same-stack Qwen2.5-7B-Instruct base. The base row and every '
               '"minus base" row use only seed 42, the one seed both checkpoints share; the difference of gaps '
               'resamples the same 55 calculators under both arm pairs in one draw.', 'tab:s30-coder-vs-base',
               [rag(h) for h in bold('Contrast', 'Gap (pp)', 'Cluster CI')], rows, 'p{7.6cm}rr', size='\\scriptsize')
    bench = pd.read_csv(bench_path).set_index('family')
    brow = [[bench.loc['qwenbase_orcd', 'checkpoint'], f"{bench.loc['qwenbase_orcd', 'humaneval']:.1f}",
             f"{bench.loc['qwenbase_orcd', 'mbpp']:.1f}"],
            [bench.loc['qwencoder', 'checkpoint'], f"{bench.loc['qwencoder', 'humaneval']:.1f}",
             f"{bench.loc['qwencoder', 'mbpp']:.1f}"]]
    t2 = table('HumanEval and MBPP, pass@1, from the Qwen2.5 blog post and Table 16 of the Qwen2.5-Coder Technical '
               'Report (arXiv:2409.12186). The coding-benchmark gain between these two checkpoints is modest next '
               'to the arithmetic-in-text collapse above.', 'tab:s30b-coder-benchmarks',
               bold('Checkpoint', 'HumanEval', 'MBPP'), brow, 'lrr')
    return t1 + '\n' + t2


# ---- #179: the three-way router assembled from committed runs (analysis/router_three_way.py) ----
def s31(points_path='output/experiments/router/router_operating_points.csv',
        tiers_path='output/experiments/router/router_tiers.csv'):
    """Library where it exists, program where it does not, abstention where the program fails;
    the agreement between the program's answer and the same model's text arithmetic is the risk
    signal that orders the operating points. Gold variant: the library on gold variables."""
    pts = pd.read_csv(points_path); tiers = pd.read_csv(tiers_path)
    pts = pts[pts.variant == 'gold']; tiers = tiers[tiers.variant == 'gold']
    labels = {'C0': 'Library only', 'C1': '+ program, arithmetic agrees', 'C2': '+ program, arithmetic disagrees',
              'C3': '+ arithmetic where the program failed'}
    items = []
    for fam, name in FAMS:
        g = pts[pts.family == fam].set_index('point')
        body = [[f'\\hspace{{1em}}{labels[c]}', f'{g.loc[c].coverage_pct:.1f}', f'{g.loc[c].selective_acc:.2f}',
                 ci(g.loc[c].selective_ci95), f'{g.loc[c].full_acc:.2f}'] for c in ('C0', 'C1', 'C2', 'C3') if c in g.index]
        items.append((name, body))
    t1 = table(('The three-way router at its four cumulative operating points: coverage, accuracy on the rows answered '
                'with a calculator-cluster interval, and full-set accuracy with an abstention counted wrong. Full '
                '1{,}100 cases, five seeds, 1.2 model calls per case.',
                'Library on its 440 cases with gold variables; elsewhere Program-Solve, with Open-book arithmetic as '
                'the agreement check; the last row answers the program failures with arithmetic. Assembled offline '
                'from the committed runs.'),
               'tab:s31-router', bold('Operating point', 'Coverage \\%', 'Acc.\\ answered', 'Cluster CI', 'Acc.\\ full'),
               grouped(items, 5), 'lrrrr')
    tl = {'T0': 'Library', 'T1': 'Program, arithmetic agrees', 'T2': 'Program, arithmetic disagrees', 'T3': 'Program failed'}
    items = []
    for fam, name in FAMS:
        g = tiers[tiers.family == fam].set_index('tier')
        body = [[f'\\hspace{{1em}}{tl[t]}', f'{g.loc[t].share_pct:.1f}', f'{g.loc[t].prog_acc:.2f}', f'{g.loc[t].arith_acc:.2f}']
                for t in ('T0', 'T1', 'T2', 'T3') if t in g.index]
        items.append((name, body))
    t2 = table(('The rows behind the router, by tier: share of the 5{,}500 case-seed rows, and the accuracy of '
                'Program-Solve and of Open-book arithmetic on those same rows.',
                'Where the two routes agree they are right together; where they disagree the program is the better '
                'bet in every family; where the program failed, arithmetic alone is below its own full-set accuracy.'),
               'tab:s31b-router-tiers', bold('Tier', 'Share \\%', 'Program-Solve', 'Open-book'), grouped(items, 4), 'lrrr')
    return t1 + '\n' + t2


# ---- M0.5: power for the headline Program-Solve vs Open-book comparison (#168) ----
def s32(path='output/experiments/paper_paired_stats.csv'):
    """The headline comparison of every checkpoint and the Blind contrast: how big an effect the calculator-cluster
    design could detect at 80% power against what was observed, with ICC, design effect, effective n and the number
    of calculators a 5 pp effect would need (see s_power)."""
    return s_power(path)


if __name__ == '__main__':
    main()
