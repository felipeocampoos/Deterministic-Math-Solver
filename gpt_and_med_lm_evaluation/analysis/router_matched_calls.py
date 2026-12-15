"""Router (AR) on the accuracy-versus-llm_call_count frontier (issue #55).

The router samples three times and pays for extraction + solve only on
disagreement, so it spends ~3.3 LLM calls per case against 1 for every
single-call arm. This script puts AR on the calls axis next to each arm of the
ladder and asks the one question the cost frontier is for: does the extra
spend buy accuracy?

For every model family it writes (a) one row per arm with mean llm_call_count
and mean accuracy over (id, seed), plus whether the arm is Pareto-optimal on
(calls, accuracy) among the arms scored on the same 1,100 cases, and (b)
paired, id-joined gaps AR minus each arm that spends no more calls than AR,
through paper_paired_stats.paired_gap (case and cluster bootstraps, sign-flip
p, McNemar), with Holm and BH applied together within a family.

A4 is a 440/440 audit constant (zero calls), so it is never a comparator here.
Zero model calls; reads the committed per-case CSVs.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/router_matched_calls.py [out.csv]
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import (  # noqa: E402
    as_frame, bh, holm, load, paired_gap, result_files,
)

FAMILIES = ['qwen', 'qwen32b', 'phi35', 'mistral']
ARMS = ['A1', 'A2', 'A3b', 'A3', 'A5', 'AR']
ROOT = 'output/experiments/medcalc_bench_decomp_ladder_{}'


def arm_frame(fam, arm):
    root = ROOT.format(fam)
    df = load(root, arm, 'all')
    ps = result_files(root, arm, 'all')
    calls = pd.concat([pd.read_csv(p, usecols=['id', 'seed', 'llm_call_count']) for p in ps])
    calls = calls.drop_duplicates(['seed', 'id'], keep='last')
    return df.merge(calls, on=['seed', 'id'])


def main(out='output/experiments/router_matched_calls.csv'):
    arm_rows, gap_rows = [], []
    for fam in FAMILIES:
        frames = {a: arm_frame(fam, a) for a in ARMS}
        stats = {a: dict(calls=float(f.llm_call_count.mean()),
                         acc=float(f.is_correct.astype(str).str.lower().eq('true').mean() * 100),
                         n=len(f)) for a, f in frames.items()}
        for a, s in stats.items():
            dominated_by = [b for b, t in stats.items() if b != a and t['calls'] <= s['calls']
                            and t['acc'] >= s['acc'] and (t['calls'] < s['calls'] or t['acc'] > s['acc'])]
            arm_rows.append(dict(family=fam, arm=a, n_case_seed=s['n'], mean_llm_calls=round(s['calls'], 2),
                                 accuracy_pct=round(s['acc'], 2), pareto_optimal=not dominated_by,
                                 dominated_by=';'.join(dominated_by)))
        ar = as_frame(frames['AR'])
        start = len(gap_rows)
        for ref in ARMS:
            if ref == 'AR' or stats[ref]['calls'] > stats['AR']['calls']:
                continue
            g = paired_gap(ar, as_frame(frames[ref]))
            gap_rows.append(dict(family=fam, solver='AR', reference=ref, ar_calls=round(stats['AR']['calls'], 2),
                                 ref_calls=round(stats[ref]['calls'], 2), **g))
        idx = range(start, len(gap_rows))
        hp = holm([gap_rows[i]['perm_p'] for i in idx])
        bq = bh([gap_rows[i]['perm_p'] for i in idx])
        for i, h, b in zip(idx, hp, bq):
            gap_rows[i]['holm_p'] = float(h)
            gap_rows[i]['bh_q'] = float(b)
    arms = pd.DataFrame(arm_rows)
    gaps = pd.DataFrame(gap_rows)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    print(arms.to_string(index=False))
    print()
    print(gaps[['family', 'reference', 'ar_calls', 'ref_calls', 'solver_acc', 'ref_acc', 'diff_pp',
                'case95', 'cluster95', 'perm_p', 'holm_p', 'bh_q']].to_string(index=False))
    arms.to_csv(out.replace('.csv', '_arms.csv'), index=False)
    gaps.to_csv(out, index=False)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/router_matched_calls.csv')
