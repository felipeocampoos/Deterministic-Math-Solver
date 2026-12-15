"""Issue #173 (M2.1): does the Program-Solve minus Open-book gap keep growing with scale within one
model family, or does two checkpoints (7B, 32B) understate how much of the gap is already saturated?

Qwen2.5-72B-Instruct-AWQ completes the 7B -> 32B -> 72B ladder: same family, same arms (A3, E4, E1),
5 seeds, full 1,100 cases, the same token-cap-matched flags as every other family in this ladder.

Zero model calls; reads the per-case CSVs committed under output/experiments.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/scaling_ladder.py [out.csv]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import as_frame, load, paired_gap

FAMILIES = [('qwen', 'Qwen2.5-7B', 7), ('qwen32b', 'Qwen2.5-32B-AWQ', 32), ('qwen72b', 'Qwen2.5-72B-AWQ', 72)]
ROOT = 'output/experiments/medcalc_bench_decomp_ladder_{fam}'


def per_id_diff(a, b):
    """The (per-case, seed-averaged) solver-minus-reference difference and each case's calculator --
    the building block paired_gap() keeps internal, shared here so the 32B-vs-72B difference-of-gaps
    bootstrap below can resample the same calculators under two different checkpoints' arm pairs."""
    a = a[['id', 'seed', 'calculator', 'correct']]; b = b[['id', 'seed', 'correct']]
    m = a.merge(b, on=['id', 'seed'], suffixes=('_s', '_r'))
    m['d'] = m.correct_s.astype(int) - m.correct_r.astype(int)
    per_id = m.groupby('id').agg(d=('d', 'mean'), calc=('calculator', 'first'))
    return per_id.d.values * 100, per_id.calc.values


def diff_of_gaps(d_a, calc_a, d_b, calc_b, draws=10000, seed=0):
    """Cluster-bootstrap CI for (checkpoint a's gap minus checkpoint b's gap). Both sides cover the
    same 55 calculators, so drawing one calculator resample per iteration and applying it to both
    sides keeps the draw paired."""
    rng = np.random.default_rng(seed)
    g_a = [d_a[calc_a == c] for c in np.unique(calc_a)]
    g_b = [d_b[calc_b == c] for c in np.unique(calc_b)]
    k = len(g_a)
    assert k == len(g_b), 'the two sides must cover the same calculator set'
    out = np.empty(draws)
    for i in range(draws):
        pick = rng.integers(0, k, size=k)
        out[i] = (np.concatenate([g_a[j] for j in pick]).mean()
                  - np.concatenate([g_b[j] for j in pick]).mean())
    obs = d_a.mean() - d_b.mean()
    lo, hi = np.percentile(out, 2.5), np.percentile(out, 97.5)
    return round(float(obs), 2), '[%.2f, %.2f]' % (float(lo), float(hi))


def main(out='output/experiments/scaling_ladder/scaling_ladder.csv'):
    rows = []
    frames = {}
    for fam, label, params_b in FAMILIES:
        root = ROOT.format(fam=fam)
        e4 = as_frame(load(root, 'E4', 'all'))
        a3 = as_frame(load(root, 'A3', 'all'))
        e1 = as_frame(load(root, 'E1', 'all'))
        frames[fam] = dict(e4=e4, a3=a3)
        g_e4a3 = paired_gap(e4, a3)
        g_e1a3 = paired_gap(e1, a3)
        rows.append(dict(
            family=fam, checkpoint=label, params_b=params_b,
            e4_acc=g_e4a3['solver_acc'], a3_acc=g_e4a3['ref_acc'], e1_acc=g_e1a3['solver_acc'],
            e4_minus_a3_pp=g_e4a3['diff_pp'], e4_minus_a3_cluster95=g_e4a3['cluster95'],
            e1_minus_a3_pp=g_e1a3['diff_pp'], e1_minus_a3_cluster95=g_e1a3['cluster95'],
        ))
    df = pd.DataFrame(rows)
    gaps = df.e4_minus_a3_pp.tolist()
    df_monotone = all(a <= b for a, b in zip(gaps, gaps[1:]))

    # Does the 32B-to-72B step actually move the gap, or is this a plateau? Paired difference-of-
    # gaps bootstrap directly on the two checkpoints' own E4-minus-A3 gaps.
    d_32b, calc_32b = per_id_diff(frames['qwen32b']['e4'], frames['qwen32b']['a3'])
    d_72b, calc_72b = per_id_diff(frames['qwen72b']['e4'], frames['qwen72b']['a3'])
    diff_pp, cluster95 = diff_of_gaps(d_72b, calc_72b, d_32b, calc_32b)

    pd.set_option('display.width', 200)
    print(df.to_string(index=False))
    print(f'\ngap monotone across 7B -> 32B -> 72B: {df_monotone}')
    print(f'72B gap minus 32B gap: {diff_pp}pp {cluster95}')

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    step_out = Path(out).with_name('scaling_ladder_32b_vs_72b_step.csv')
    pd.DataFrame([dict(diff_pp=diff_pp, cluster95=cluster95, gap_monotone=df_monotone)]).to_csv(step_out, index=False)
    print(f'\nwrote {out}\nwrote {step_out}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/scaling_ladder/scaling_ladder.csv')
