"""Issue #170: is Qwen2.5-Coder-7B-Instruct's larger Program-Solve minus
Open-book gap explained by more reliable code, or by a worse arithmetic-in-
text baseline?

Coder ran all three arms (A3, E4, E1) at five seeds (42-46); the base
Qwen2.5-7B-Instruct comparison point is a same-stack ORCD run at seed 42
only, needed because the committed base numbers came from Modal
(output/experiments/medcalc_bench_decomp_ladder_qwen/ is a different serving
stack). A merge on (id, seed) between a five-seed and a one-seed frame keeps
only the seed both have, so every "Coder minus base" row below is implicitly
restricted to seed 42, the fair comparison.

"Difference of gaps" is the one number plain paired_gap() cannot give: not
whether Coder's or base's Program-Solve-minus-Open-book gap individually
excludes zero, but whether the two gaps differ from each other. Resampling
the same 55 calculators once per draw and taking (Coder gap − base gap) on
that draw keeps the two sides' bootstrap paired, since both cover the
identical calculator set.

Zero model calls; reads the per-case CSVs committed under output/experiments.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/coder_vs_base.py [out.csv]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import as_frame, load, paired_gap

CODER_ROOT = 'output/experiments/medcalc_bench_decomp_ladder_qwencoder'
BASE_ROOT = 'output/experiments/medcalc_bench_decomp_ladder_qwenbase_orcd'

# Same schema as analysis/coding_benchmarks.csv (#165/#184: family, checkpoint,
# humaneval, mbpp, source, note), so these two rows can be appended there
# once that PR lands, instead of duplicating a second benchmark table.
# Qwen2.5-7B-Instruct from the Qwen team's own Qwen2.5 blog post; Qwen2.5-
# Coder-7B-Instruct pass@1 from Table 16 of the Qwen2.5-Coder Technical
# Report (arXiv:2409.12186), "7 Evaluation on Instruct Models".
BENCHMARKS = [
    dict(family='qwenbase_orcd', checkpoint='Qwen2.5-7B-Instruct', humaneval=84.8, mbpp=79.2,
         source='https://qwenlm.github.io/blog/qwen2.5-llm/',
         note="Qwen's own evaluation of the bf16 instruct model"),
    dict(family='qwencoder', checkpoint='Qwen2.5-Coder-7B-Instruct', humaneval=88.4, mbpp=83.5,
         source='https://arxiv.org/abs/2409.12186',
         note='Table 16, pass@1, Qwen2.5-Coder Technical Report'),
]


def per_id_diff(a, b):
    """The (per-case, seed-averaged) solver-minus-reference difference and
    each case's calculator, the building block paired_gap() keeps internal.
    Shared here so the difference-of-gaps bootstrap below can resample the
    same 55 calculators under two different arm pairs."""
    a = a[['id', 'seed', 'calculator', 'correct']]; b = b[['id', 'seed', 'correct']]
    m = a.merge(b, on=['id', 'seed'], suffixes=('_s', '_r'))
    m['d'] = m.correct_s.astype(int) - m.correct_r.astype(int)
    per_id = m.groupby('id').agg(d=('d', 'mean'), calc=('calculator', 'first'))
    return per_id.d.values * 100, per_id.calc.values


def diff_of_gaps(d_coder, calc_coder, d_base, calc_base, draws=10000, seed=0):
    """Cluster-bootstrap CI for (Coder's gap − base's gap). Both sides cover
    the same 55 calculators, so drawing one calculator resample per iteration
    and applying it to both sides keeps the draw paired."""
    rng = np.random.default_rng(seed)
    g_coder = [d_coder[calc_coder == c] for c in np.unique(calc_coder)]
    g_base = [d_base[calc_base == c] for c in np.unique(calc_base)]
    k = len(g_coder)
    assert k == len(g_base), 'the two sides must cover the same calculator set'
    out = np.empty(draws)
    for i in range(draws):
        pick = rng.integers(0, k, size=k)
        out[i] = (np.concatenate([g_coder[j] for j in pick]).mean()
                  - np.concatenate([g_base[j] for j in pick]).mean())
    obs = d_coder.mean() - d_base.mean()
    lo, hi = np.percentile(out, 2.5), np.percentile(out, 97.5)
    return round(float(obs), 2), '[%.2f, %.2f]' % (float(lo), float(hi))


def main(out='output/experiments/coder_vs_base/coder_vs_base.csv'):
    e4_coder = as_frame(load(CODER_ROOT, 'E4', 'all'))
    a3_coder = as_frame(load(CODER_ROOT, 'A3', 'all'))
    e4_base = as_frame(load(BASE_ROOT, 'E4', 'all'))
    a3_base = as_frame(load(BASE_ROOT, 'A3', 'all'))

    rows = []
    g = paired_gap(e4_coder, a3_coder)
    rows.append(dict(contrast='Coder: Program-Solve minus Open-book (5 seeds)', diff_pp=g['diff_pp'], cluster95=g['cluster95']))
    g = paired_gap(e4_base, a3_base)
    rows.append(dict(contrast='Base/ORCD: Program-Solve minus Open-book (seed 42)', diff_pp=g['diff_pp'], cluster95=g['cluster95']))
    g = paired_gap(a3_coder, a3_base)
    rows.append(dict(contrast='Open-book, Coder minus base (seed 42)', diff_pp=g['diff_pp'], cluster95=g['cluster95']))
    g = paired_gap(e4_coder, e4_base)
    rows.append(dict(contrast='Program-Solve, Coder minus base (seed 42)', diff_pp=g['diff_pp'], cluster95=g['cluster95']))

    d_coder, calc_coder = per_id_diff(e4_coder, a3_coder)
    d_base, calc_base = per_id_diff(e4_base, a3_base)
    diff_pp, cluster95 = diff_of_gaps(d_coder, calc_coder, d_base, calc_base)
    rows.append(dict(contrast="Difference of gaps (Coder's gap minus base's gap)", diff_pp=diff_pp, cluster95=cluster95))

    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(df.to_string(index=False))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f'\nwrote {out}')

    bench = pd.DataFrame(BENCHMARKS)
    bench_out = Path(out).with_name('coding_benchmarks.csv')
    print('\n' + bench[['family', 'checkpoint', 'humaneval', 'mbpp']].to_string(index=False))
    bench.to_csv(bench_out, index=False)
    print(f'wrote {bench_out}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/coder_vs_base/coder_vs_base.csv')
