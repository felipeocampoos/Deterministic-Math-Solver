"""Descriptive cross-checkpoint decomposition of the Program-Solve (E4) minus Open-book (A3) gap.
Zero model calls.

For every checkpoint with committed E4 and A3 runs under output/experiments/medcalc_bench_decomp_ladder_*
(restricted to the keys of LABELS), the headline gap on the paired (case, seed) rows is split by whether
the E4 program returned a value (tool_status == 'computed', the "valid" rows) or not (the "failed" rows).
With f the no-value rate, the split is an exact accounting identity:

    gap = (1 - f) * (E4 - A3 on valid rows) + f * (E4 - A3 on failed rows)

The second term reduces to -f * (A3 accuracy on failed rows) only if every failed E4 row is scored
incorrect. That holds in the committed runs (e4_acc_on_failed == 0 in gap_decomposition.csv, checked by
tests/test_cross_family_gap_decomposition.py), but the code keeps the general form so the identity does
not depend on it.

The split is descriptive. Valid rows are selected by E4's own behaviour, so the valid-row margin is a
comparison on a subset E4 chose, not an estimate of what executing a program adds. A3 is scored on the
same valid and failed rows (paired), because the cases on which programs fail are harder for A3 too.
The headline gap and its calculator-cluster interval come from paper_paired_stats.paired_gap; the
valid-row margin gets its own calculator-cluster bootstrap interval (whole calculators resampled, all
seeds of a case kept together). No pooled estimate across checkpoints is computed: the checkpoints are
evaluated on the same cases and several are from one model family, so their gaps are not independent.

Outputs: output/experiments/cross_family/gap_decomposition.csv (one row per checkpoint),
gap_decomposition_summary.csv (descriptive counts and correlations over the rows), and
gap_decomposition.png. Only checkpoints whose result trees are committed on the current branch appear.

Usage, from any directory (paths resolve against gpt_and_med_lm_evaluation/; without matplotlib the figure is
skipped with a warning and the CSVs are still written):
  python analysis/cross_family_gap_decomposition.py [--out-dir output/experiments/cross_family] [--no-figure]
"""
import argparse
import glob
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import as_frame, load, paired_gap, result_files  # noqa: E402

LABELS = {'qwen': 'Qwen2.5-7B', 'qwen32b': 'Qwen2.5-32B-AWQ', 'qwen72b': 'Qwen2.5-72B-AWQ', 'qwencoder': 'Qwen2.5-Coder-7B',
          'mistral': 'Mistral-7B-v0.3', 'phi35': 'Phi-3.5-mini', 'llama': 'Llama-3.1-8B', 'medgemma4b': 'MedGemma-4B-it'}
EVAL_DIR = Path(__file__).resolve().parents[1]
EXPERIMENTS = EVAL_DIR / 'output' / 'experiments'
ROOT = str(EXPERIMENTS / 'medcalc_bench_decomp_ladder_{fam}')
log = logging.getLogger(__name__)


def families():
    """Checkpoint keys (those in LABELS) whose directory holds E4 and A3 results under the canonical
    layout; scratch re-runs such as *_qwenbase_orcd are not checkpoints of the study and are skipped."""
    prefix = ROOT.format(fam='')
    out = []
    for d in sorted(glob.glob(ROOT.format(fam='*'))):
        fam = d[len(prefix):]
        if fam in LABELS and result_files(d, 'E4', 'all') and result_files(d, 'A3', 'all'):
            out.append(fam)
    return out


def status_frame(root):
    """(id, seed, tool_status) of the E4 run, read from the same files and with the same
    de-duplication as paper_paired_stats.load, so it describes exactly the rows that are scored."""
    df = pd.concat([pd.read_csv(p, usecols=['id', 'seed', 'tool_status']) for p in result_files(root, 'E4', 'all')])
    return df.drop_duplicates(['seed', 'id'], keep='last')


def join(e4, a3, status):
    """Paired (id, seed) frame with correct_e4, correct_a3, tool_status, calculator.
    Every join is checked to be one-to-one and to cover all rows of both arms: a decomposition over a
    partial or duplicated join would not sum to the headline gap that paired_gap reports."""
    keys = ['id', 'seed']
    for name, df in (('E4', e4), ('A3', a3), ('E4 tool_status', status)):
        dup = int(df.duplicated(keys).sum())
        assert dup == 0, f'{name}: {dup} duplicated (id, seed) rows'
    m = e4[keys + ['calculator', 'correct']].merge(a3[keys + ['correct']], on=keys, how='outer', suffixes=('_e4', '_a3'),
                                                   validate='one_to_one', indicator=True)
    cover = m._merge.value_counts()
    assert (m._merge == 'both').all(), f'E4 and A3 do not cover the same (id, seed) rows: {cover.to_dict()}'
    m = m.drop(columns='_merge').merge(status[keys + ['tool_status']], on=keys, how='left', validate='one_to_one')
    missing = int(m.tool_status.isna().sum())
    assert missing == 0, f'{missing} scored E4 rows have no tool_status'
    assert len(m) == len(e4) == len(a3), (len(m), len(e4), len(a3))
    return m


def split(m):
    """Exact split of the paired gap by E4 tool_status, in pp. Returns the general form (with the
    failed-row E4 accuracy term) and the counts it rests on."""
    valid = (m.tool_status == 'computed').to_numpy()
    e4, a3 = m.correct_e4.astype(bool).to_numpy(), m.correct_a3.astype(bool).to_numpy()
    d = e4.astype(int) - a3.astype(int)
    f = 1 - valid.mean()
    mean = lambda x, s: float(x[s].mean()) if s.any() else 0.0
    margin_valid, margin_failed = mean(d, valid), mean(d, ~valid)
    return dict(n_case_seed=len(m), n_failed_rows=int((~valid).sum()), n_failed_rows_e4_correct=int((e4 & ~valid).sum()),
                gap_exact_pp=100 * float(d.mean()), no_value_pct=100 * f,
                e4_acc_on_valid=100 * mean(e4, valid), a3_acc_on_valid=100 * mean(a3, valid), margin_valid_pp=100 * margin_valid,
                e4_acc_on_failed=100 * mean(e4, ~valid), a3_acc_on_failed=100 * mean(a3, ~valid), margin_failed_pp=100 * margin_failed,
                valid_term_pp=100 * (1 - f) * margin_valid, failed_term_pp=100 * f * margin_failed)


def margin_cluster_ci(m, draws=10000, seed=0):
    """Percentile 95% calculator-cluster bootstrap interval for the valid-row margin (pp): whole
    calculators are resampled with all their cases and seeds, and the margin is recomputed as the
    ratio of summed valid-row differences to the number of valid rows in the resample."""
    valid = (m.tool_status == 'computed').to_numpy()
    d = m.correct_e4.astype(int).to_numpy() - m.correct_a3.astype(int).to_numpy()
    g = pd.DataFrame(dict(calc=m.calculator.to_numpy(), s=np.where(valid, d, 0), n=valid.astype(int))).groupby('calc')[['s', 'n']].sum()
    s, n = g.s.to_numpy(), g.n.to_numpy(); k = len(g)
    rng = np.random.default_rng(seed); pick = rng.integers(0, k, size=(draws, k))
    num, den = s[pick].sum(axis=1), n[pick].sum(axis=1)
    est = 100 * num[den > 0] / den[den > 0]
    lo, hi = np.percentile(est, [2.5, 97.5])
    return '[%.2f, %.2f]' % (lo, hi), float(lo), float(hi)


def decompose(fam, draws=10000):
    root = ROOT.format(fam=fam)
    e4, a3 = as_frame(load(root, 'E4', 'all')), as_frame(load(root, 'A3', 'all'))
    g = paired_gap(e4, a3, draws=draws)
    m = join(e4, a3, status_frame(root))
    s = split(m)
    assert abs(s['gap_exact_pp'] - g['diff_pp']) < 0.006, (fam, s['gap_exact_pp'], g['diff_pp'])
    assert abs(s['valid_term_pp'] + s['failed_term_pp'] - s['gap_exact_pp']) < 1e-9
    ci, lo, hi = margin_cluster_ci(m, draws=draws)
    r2 = lambda x: round(x, 2)
    return dict(family=fam, model=LABELS[fam], n_case_seed=s['n_case_seed'], e4_acc=r2(100 * m.correct_e4.mean()), a3_acc=r2(100 * m.correct_a3.mean()),
                gap_pp=g['diff_pp'], cluster95=g['cluster95'], perm_p=g['perm_p'],
                no_value_pct=r2(s['no_value_pct']), n_failed_rows=s['n_failed_rows'],
                e4_acc_on_valid=r2(s['e4_acc_on_valid']), a3_acc_on_valid=r2(s['a3_acc_on_valid']),
                margin_valid_pp=r2(s['margin_valid_pp']), margin_valid_cluster95=ci, margin_valid_ci_excludes_zero=bool(lo > 0 or hi < 0),
                e4_acc_on_failed=r2(s['e4_acc_on_failed']), a3_acc_on_failed=r2(s['a3_acc_on_failed']), margin_failed_pp=r2(s['margin_failed_pp']),
                valid_term_pp=r2(s['valid_term_pp']), failed_term_pp=r2(s['failed_term_pp']), gap_exact_pp=round(s['gap_exact_pp'], 4))


def summary(t):
    """Descriptive counts over the committed checkpoints. No pooled effect and no test: the rows share
    cases and are few, so the correlations describe these rows only."""
    return dict(n_checkpoints=len(t), checkpoints=';'.join(t.family),
                n_positive_observed_margin_valid=int((t.margin_valid_pp > 0).sum()),
                n_margin_valid_cluster_ci_excludes_zero=int(t.margin_valid_ci_excludes_zero.sum()),
                n_positive_gap=int((t.gap_pp > 0).sum()),
                spearman_gap_vs_no_value=round(float(t.gap_pp.rank().corr(t.no_value_pct.rank())), 3) if len(t) > 2 else np.nan,
                pearson_gap_vs_no_value=round(float(t.gap_pp.corr(t.no_value_pct)), 3) if len(t) > 2 else np.nan,
                n_failed_rows_e4_correct=int(round((t.e4_acc_on_failed * t.n_failed_rows / 100).sum())))


def figure(t, path):
    """Write the two-panel figure; returns False (with a logged warning) when matplotlib is not installed."""
    try:
        import matplotlib
    except ImportError:
        log.warning('matplotlib is not installed; skipping %s (the CSVs are written)', path)
        return False
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = t.sort_values('gap_pp')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=300, gridspec_kw=dict(wspace=0.45, width_ratios=[1.15, 1]))
    ax = axes[0]; y = np.arange(len(t))
    ax.barh(y, t.valid_term_pp, color='#4c72b0', height=0.6, label='valid-row term: (1 - f) x margin on rows with a value')
    ax.barh(y, t.failed_term_pp, color='#dd8452', height=0.6, label='failed-row term: f x (E4 - A3) on rows without a value')
    ax.plot(t.gap_pp, y, 'o', color='black', ms=4, label='headline gap (sum of the two terms)')
    ax.axvline(0, color='0.3', lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(t.model); ax.set_xlabel('Program-Solve minus Open-book (pp)')
    ax.set_title('Split of the gap by E4 tool status', loc='left'); ax.margins(x=0.1, y=0.08)
    ax.legend(frameon=False, fontsize=6, loc='upper center', bbox_to_anchor=(0.45, -0.22), ncol=1)
    ax = axes[1]
    ax.scatter(t.no_value_pct, t.gap_pp, color='black', s=16, zorder=3)
    order = t.sort_values('gap_pp', ascending=False).reset_index(drop=True)
    for i, r in order.iterrows():
        dy = 4 if i % 2 == 0 else -9
        ax.annotate(r.model, (r.no_value_pct, r.gap_pp), textcoords='offset points', xytext=(4, dy), fontsize=6)
    ax.axhline(0, color='0.3', lw=0.8); ax.set_xlabel('E4 no-value rate f (%)'); ax.set_ylabel('headline gap (pp)')
    ax.set_title(f'No-value rate and gap ({len(t)} checkpoints)', loc='left'); ax.margins(x=0.15, y=0.18)
    for a in axes:
        a.spines[['top', 'right']].set_visible(False)
    fig.savefig(path, bbox_inches='tight'); plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out-dir', default=str(EXPERIMENTS / 'cross_family')); ap.add_argument('--draws', type=int, default=10000)
    ap.add_argument('--no-figure', action='store_true')
    a = ap.parse_args(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame([decompose(f, a.draws) for f in families()]).sort_values('gap_pp', ascending=False)
    t.to_csv(out / 'gap_decomposition.csv', index=False)
    pd.DataFrame([summary(t)]).to_csv(out / 'gap_decomposition_summary.csv', index=False)
    if not a.no_figure:
        figure(t, out / 'gap_decomposition.png')
    print(t[['family', 'gap_pp', 'cluster95', 'no_value_pct', 'margin_valid_pp', 'margin_valid_cluster95', 'e4_acc_on_failed', 'valid_term_pp', 'failed_term_pp']].to_string(index=False))
    print(pd.DataFrame([summary(t)]).to_string(index=False))


if __name__ == '__main__':
    main()
