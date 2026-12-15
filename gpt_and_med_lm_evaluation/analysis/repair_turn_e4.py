"""Issue #171 (M1.2): does a repair turn -- show the executor's error, let the model try the
program once more -- recover a real share of Program-Solve's no-valid-answer rate, and does the
Program-Solve minus Open-book gap move when it's added?

E4R is exactly E4 (formula and gold variables given) plus one corrective turn after a failed
program: `--program-open-book --program-repair-attempts 1`. The repair mechanism itself is
arm-agnostic (confirmed by tests/test_program_solve.py's
test_repair_combines_with_open_book_e4r_keeps_formula_and_retries_once); this script only reads
whatever E4R data exists under output/experiments/medcalc_bench_decomp_ladder_<family>/E4R/ and
compares it against the same family's committed E4 and A3.

Two things reported per family:
  - no-valid-answer recovery: outcome_taxonomy's no_answer rate (generation_failure +
    execution_failure + unparseable) for E4 vs E4R, plus, within E4R, the no_answer rate among
    only the rows a repair turn actually fired on (retry_invoked=True) -- the rate repair itself
    is operating on, not diluted by the rows that never needed it.
  - gap movement: paired_gap(E4R, A3) vs the existing paired_gap(E4, A3), plus a paired
    difference-of-gaps bootstrap for "does adding repair change the gap" directly (the same
    construction as analysis/coder_vs_base.py's diff_of_gaps, resampling the same calculator set
    once per draw so both sides of the difference stay paired).

A family with no E4R data yet is skipped, not an error: this script is meant to be re-run as each
family's campaign lands, not to require all of them at once.

Mechanism probe, not a new headline arm: stays out of paper_paired_stats.PLAN, the same precedent
as #170's coder_vs_base.py and #199's prospective_power.py.

Zero model calls; reads the per-case CSVs committed under output/experiments.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/repair_turn_e4.py [out_dir]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import as_frame, load, paired_gap, result_files
import outcome_taxonomy as tax

FAMILIES = {'qwen': 'Qwen2.5-7B', 'qwen32b': 'Qwen2.5-32B-AWQ', 'qwencoder': 'Qwen2.5-Coder-7B'}
ROOT = 'output/experiments/medcalc_bench_decomp_ladder_{fam}'


def per_id_diff(a, b):
    """The (per-case, seed-averaged) solver-minus-reference difference and each case's
    calculator -- the building block paired_gap() keeps internal, shared here so the
    difference-of-gaps bootstrap below can resample the same calculators under two arm pairs."""
    a = a[['id', 'seed', 'calculator', 'correct']]; b = b[['id', 'seed', 'correct']]
    m = a.merge(b, on=['id', 'seed'], suffixes=('_s', '_r'))
    m['d'] = m.correct_s.astype(int) - m.correct_r.astype(int)
    per_id = m.groupby('id').agg(d=('d', 'mean'), calc=('calculator', 'first'))
    return per_id.d.values * 100, per_id.calc.values


def diff_of_gaps(d_e4r, calc_e4r, d_e4, calc_e4, draws=10000, seed=0):
    """Cluster-bootstrap CI for (E4R's gap minus E4's gap). Both sides cover the same calculator
    set, so drawing one calculator resample per iteration and applying it to both sides keeps the
    draw paired."""
    rng = np.random.default_rng(seed)
    g_e4r = [d_e4r[calc_e4r == c] for c in np.unique(calc_e4r)]
    g_e4 = [d_e4[calc_e4 == c] for c in np.unique(calc_e4)]
    k = len(g_e4r)
    assert k == len(g_e4), 'the two sides must cover the same calculator set'
    out = np.empty(draws)
    for i in range(draws):
        pick = rng.integers(0, k, size=k)
        out[i] = (np.concatenate([g_e4r[j] for j in pick]).mean()
                  - np.concatenate([g_e4[j] for j in pick]).mean())
    obs = d_e4r.mean() - d_e4.mean()
    lo, hi = np.percentile(out, 2.5), np.percentile(out, 97.5)
    return round(float(obs), 2), '[%.2f, %.2f]' % (float(lo), float(hi))


def no_answer_stats(d, arm):
    """outcome_taxonomy's no_answer rate for one arm's already-loaded rows `d`. For E4R, also
    break the rate out among only the rows a repair turn actually fired on
    (retry_invoked=True) -- the population repair is actually operating on, not diluted by every
    row that never needed it. Split from the file-loading wrapper below so it can be tested
    against a hand-built frame instead of a fake results-CSV directory tree."""
    labels = tax.outcome(d)
    c = tax.counts(labels)
    out = dict(arm=arm, n_rows=c['n_rows'], no_answer_pct=round(100 * c['no_answer'] / c['n_rows'], 2))
    if arm == 'E4R':
        retried = d.retry_invoked.astype(bool)
        out['retried_rows'] = int(retried.sum())
        out['retried_pct'] = round(100 * retried.sum() / c['n_rows'], 2)
        lbl_retried = labels[retried.values]
        out['retried_no_answer_pct'] = (
            round(100 * lbl_retried.isin(tax.NO_ANSWER).sum() / len(lbl_retried), 2) if len(lbl_retried) else float('nan')
        )
    return out


def no_answer_rate(root, arm):
    """Read one arm's committed results CSVs and hand them to no_answer_stats."""
    paths = result_files(root, arm, 'all')
    extra = ('retry_invoked', 'formulate_repair_attempts_used') if arm == 'E4R' else ()
    return no_answer_stats(tax.read_rows(paths, extra_cols=extra), arm)


def main(out='output/experiments/repair_turn_e4/repair_turn_e4.csv'):
    no_answer_rows, gap_rows = [], []
    for fam, label in FAMILIES.items():
        root = ROOT.format(fam=fam)
        if not result_files(root, 'E4R', 'all'):
            print(f'skip {fam}: no E4R data yet')
            continue

        no_e4, no_e4r = no_answer_rate(root, 'E4'), no_answer_rate(root, 'E4R')
        recovered_pp = round(no_e4['no_answer_pct'] - no_e4r['no_answer_pct'], 2)
        no_answer_rows.append(dict(
            family=fam, model=label,
            e4_no_answer_pct=no_e4['no_answer_pct'], e4r_no_answer_pct=no_e4r['no_answer_pct'],
            no_answer_recovered_pp=recovered_pp,
            e4r_retried_pct=no_e4r['retried_pct'], e4r_retried_no_answer_pct=no_e4r['retried_no_answer_pct'],
        ))

        e4 = as_frame(load(root, 'E4', 'all')); e4r = as_frame(load(root, 'E4R', 'all')); a3 = as_frame(load(root, 'A3', 'all'))
        g_e4, g_e4r = paired_gap(e4, a3), paired_gap(e4r, a3)
        d_e4, calc_e4 = per_id_diff(e4, a3); d_e4r, calc_e4r = per_id_diff(e4r, a3)
        diff_pp, cluster95 = diff_of_gaps(d_e4r, calc_e4r, d_e4, calc_e4)
        gap_rows.append(dict(
            family=fam, model=label,
            e4_gap_pp=g_e4['diff_pp'], e4_cluster95=g_e4['cluster95'],
            e4r_gap_pp=g_e4r['diff_pp'], e4r_cluster95=g_e4r['cluster95'],
            gap_diff_pp=diff_pp, gap_diff_cluster95=cluster95,
        ))

    pd.set_option('display.width', 200)
    no_answer_df, gap_df = pd.DataFrame(no_answer_rows), pd.DataFrame(gap_rows)
    if len(no_answer_df):
        print(no_answer_df.to_string(index=False)); print()
        print(gap_df.to_string(index=False))
    else:
        print('no family has E4R data yet; nothing to report')
        return

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    no_answer_df.to_csv(out, index=False)
    gap_out = Path(out).with_name('repair_turn_e4_gap.csv')
    gap_df.to_csv(gap_out, index=False)
    print(f'\nwrote {out}\nwrote {gap_out}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/repair_turn_e4/repair_turn_e4.csv')
