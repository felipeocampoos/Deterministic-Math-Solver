"""Is the Program-Solve advantage over Open-book arithmetic carried by the model's ability to write code?

The mediation hypothesis: the executor helps to the extent the model produces a program that runs,
not because of clinical knowledge. Two views of it, both zero-GPU on the committed per-case CSVs.

1. Per checkpoint, the E4 - A3 gap (Program-Solve minus Open-book arithmetic) next to the valid-program
   rate (rows whose executor status is "computed") and the public HumanEval and MBPP scores in
   analysis/coding_benchmarks.csv, with Pearson and Spearman correlations. Four checkpoints is a
   descriptive signal, not a powered test: at n = 4 the smallest two-sided exact Spearman p-value is
   2/24 = 0.083, so no result here can reach 0.05, and no p-value is reported. The valid-program-rate
   correlation is partly mechanical, not just descriptive: term_not_ran_pp (below) is a direct function
   of (1 - s), and that term sits inside gap_pp, so the gap and the valid-program rate are not fully
   independent quantities. HumanEval and MBPP, external and untouched by that arithmetic, are the two
   mediators this circularity does not apply to.
2. A case-level decomposition that does not depend on n = 4. Write s for the share of rows where the
   program ran. Then
       gap = s * (E4 - A3 on rows where it ran) + (1 - s) * (E4 - A3 on rows where it did not),
   which separates what the program adds when it runs from what is lost when it does not. A failed
   program scores wrong, so the second term is minus Open-book's accuracy on those rows.
3. Leave-one-out on the four correlations of view 1: drop each checkpoint in turn and recompute Pearson
   and Spearman for the remaining three against each mediator, so a reader can see how much one point
   (here, Mistral, the family whose gap and valid-program rate both move the furthest from the other
   three) is carrying the n=4 result, rather than reading three correlations as three independent
   confirmations.

Gate call for #165: partially supported. The conditional gap (view 2, rows where the program ran) is
+5.6 to +8.5pp in all four checkpoints; the headline gaps differ mainly because of what is lost when the
program does not run, which tracks valid-program rate. Execution reliability, not clinical knowledge, is
the mechanism this correlational evidence points to -- Qwen2.5-Coder-7B (#170) is the controlled test of
that claim, and it does not confirm the more specific prediction that a code-specialised model runs more
reliable programs.

  python analysis/coding_mediation.py [out_dir]

writes coding_mediation.csv, coding_correlation.csv and coding_correlation_loo.csv under out_dir (default
output/experiments/coding_mediation/). Run from gpt_and_med_lm_evaluation/.
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import result_files, paired_gap, as_frame

ROOT = Path('output/experiments')
FAMS = ['qwen', 'qwen32b', 'mistral', 'phi35']
BENCH = Path('analysis/coding_benchmarks.csv')
VALID = 'computed'


def read_arm(root, arm, cols):
    """Per-case rows of one arm, one per (seed, id), later runs winning, as paper_paired_stats.load does."""
    ps = result_files(root, arm, 'all')
    return pd.concat([pd.read_csv(p, usecols=cols) for p in ps]).drop_duplicates(['seed', 'id'], keep='last')


def decompose(e4, a3):
    """e4 carries is_correct and tool_status, a3 carries is_correct; both keyed on (id, seed).

    Returns the valid-program share s, accuracies, and the two terms whose sum is the gap."""
    m = e4.merge(a3, on=['id', 'seed'], suffixes=('_e4', '_a3'))
    ran = m.tool_status == VALID
    s = float(ran.mean())
    e4c, a3c = m.is_correct_e4.astype(float), m.is_correct_a3.astype(float)
    when_ran = 100 * float(e4c[ran].mean() - a3c[ran].mean()) if ran.any() else 0.0
    when_not = 100 * float(e4c[~ran].mean() - a3c[~ran].mean()) if (~ran).any() else 0.0
    return dict(n_case_seed=len(m), valid_program_rate=100 * s,
                e4_acc=100 * float(e4c.mean()), a3_acc=100 * float(a3c.mean()),
                gap_pp=100 * float(e4c.mean() - a3c.mean()),
                e4_acc_when_ran=100 * float(e4c[ran].mean()), a3_acc_when_ran=100 * float(a3c[ran].mean()),
                gap_when_ran_pp=when_ran, a3_acc_when_not_ran=(100 * float(a3c[~ran].mean()) if (~ran).any() else float('nan')),
                term_ran_pp=s * when_ran, term_not_ran_pp=(1 - s) * when_not)


def conditional_gap(e4, a3):
    """E4 - A3 on only the (id, seed) rows where the program ran, through the paper's own paired_gap.

    Both frames are cut to the same rows, so the interval is the calculator-cluster bootstrap of the gap
    conditional on the program having run. Conditioning is on a post-treatment outcome: the rows where
    a program fails need not be a random subset, which is why a3_acc_when_not_ran is reported beside it."""
    keep = e4.loc[e4.tool_status == VALID, ['id', 'seed']]
    g = paired_gap(as_frame(e4.merge(keep, on=['id', 'seed'])), as_frame(a3.merge(keep, on=['id', 'seed'])))
    return dict(gap_when_ran_cluster95=g['cluster95'], gap_when_ran_calculators=g['n_calc'])


def correlations(df):
    """Pearson and Spearman of the gap against each candidate mediator, across checkpoints.
    Spearman is Pearson on the ranks by definition; computed that way because this environment
    has no scipy (pandas' 'spearman' method imports scipy.stats.spearmanr internally)."""
    rows = []
    for col in ('valid_program_rate', 'humaneval', 'mbpp'):
        rows.append(dict(mediator=col, n=len(df),
                         pearson=float(df.gap_pp.corr(df[col])),
                         spearman=float(df.gap_pp.rank().corr(df[col].rank()))))
    return pd.DataFrame(rows)


def leave_one_out(df):
    """Drop each checkpoint in turn and recompute correlations() on the remaining three, so a reader
    can see how far the four-point result swings on a single family, rather than reading three
    mediator correlations as three independent confirmations at n=4."""
    rows = []
    for dropped in df.family:
        sub = correlations(df[df.family != dropped])
        for _, r in sub.iterrows():
            rows.append(dict(dropped=dropped, mediator=r.mediator, pearson=r.pearson, spearman=r.spearman))
    return pd.DataFrame(rows)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'coding_mediation')
    out.mkdir(parents=True, exist_ok=True)
    bench = pd.read_csv(BENCH).set_index('family')
    rows = []
    for fam in FAMS:
        root = ROOT / f'medcalc_bench_decomp_ladder_{fam}'
        e4 = read_arm(root, 'E4', ['id', 'seed', 'is_correct', 'calculator_name', 'tool_status'])
        a3 = read_arm(root, 'A3', ['id', 'seed', 'is_correct', 'calculator_name'])
        rows.append(dict(family=fam, checkpoint=bench.loc[fam, 'checkpoint'], **decompose(e4, a3), **conditional_gap(e4, a3),
                         humaneval=bench.loc[fam, 'humaneval'], mbpp=bench.loc[fam, 'mbpp']))
    df = pd.DataFrame(rows)
    df.to_csv(out / 'coding_mediation.csv', index=False)
    corr = correlations(df)
    corr.to_csv(out / 'coding_correlation.csv', index=False)
    loo = leave_one_out(df)
    loo.to_csv(out / 'coding_correlation_loo.csv', index=False)
    for r in rows:
        print(f"{r['family']:8s} gap {r['gap_pp']:+6.2f} = ran {r['term_ran_pp']:+6.2f} + not-ran {r['term_not_ran_pp']:+6.2f}"
              f"   valid {r['valid_program_rate']:5.1f}%  conditional gap {r['gap_when_ran_pp']:+6.2f} {r['gap_when_ran_cluster95']}"
              f"   HumanEval {r['humaneval']:.1f} MBPP {r['mbpp']:.1f}")
    print()
    print(corr.round(3).to_string(index=False))
    print()
    print('leave-one-out (dropped checkpoint, mediator, Pearson, Spearman on the remaining three):')
    print(loo.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
