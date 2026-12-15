"""What the 120-word note cap on the note-only arm was worth (#30, #99).

The archived note-only arm runs `one_shot_cot`, whose case text is capped at
min(max_case_words, one_shot_case_words) = 120 words, while Open-book,
Reference and the program arms read 250. Every note-only comparison in the
paper therefore straddles a note-length difference. PR #99 makes that cap a
flag; this run turns it into a measurement.

Three arms per family, same model, same seeds 42 to 46, same 1,100 cases:

  one_shot_120   the archived arm, from the decomposition ladder (A1)
  one_shot_250   the same arm with --one-shot-case-words 250
  zero_shot      no in-context example at all, the whole 250-word budget

Caveat, from the run manifests: one_shot_250 and zero_shot were launched with
entity_mode=gold, the archived one_shot_120 with entity_mode=none, so every gap
against one_shot_120 below moves note length and variable access together.
analysis/note_budget_entity_none.py holds each fixed in turn using the
entity-none 250-word one-shot runs (medcalc_bench_lenmatch_entitynone_{fam}).

Reports, per family and per gap: the paired difference on case id, an exact
McNemar, a sign-flip permutation p, a case bootstrap CI, a calculator-cluster
bootstrap CI, Holm within family, and a TOST verdict at a 2pp margin, which is
the margin #30 named. Also reports each arm against Open-book (A3) so the
paper can say how much of the note-only gap was the cap.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/note_budget_lenmatch.py [out.csv]
"""
import glob, sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

FAMILIES = {
    'qwen': 'Qwen_Qwen2.5-7B-Instruct',
    'mistral': 'mistralai_Mistral-7B-Instruct-v0.3',
    'qwen32b': 'Qwen_Qwen2.5-32B-Instruct-AWQ',
    'phi35': 'microsoft_Phi-3.5-mini-instruct',
}
COLS = ['id', 'seed', 'is_correct', 'calculator_name']


def _read(paths):
    if not paths:
        return None
    d = pd.concat([pd.read_csv(p, usecols=COLS) for p in paths]).drop_duplicates(['seed', 'id'], keep='last')
    d['is_correct'] = d.is_correct.astype(bool)
    return d


def load(fam, arm):
    """arm: one_shot_120 (archived ladder), one_shot_250 or zero_shot (this run), a3 (Open-book)."""
    if arm == 'one_shot_120':
        pat = f'output/experiments/medcalc_bench_decomp_ladder_{fam}/A1/test/*/*/one_shot_cot/*/all/results_*.csv'
    elif arm == 'a3':
        pat = f'output/experiments/medcalc_bench_decomp_ladder_{fam}/A3/test/*/*/medcalc_open_book/*/all/results_*.csv'
    else:
        method = 'one_shot_cot' if arm == 'one_shot_250' else 'zero_shot_cot'
        pat = f'output/experiments/medcalc_bench_lenmatch_{fam}/test/*/*/{method}/*/all/results_*.csv'
    return _read([p for p in sorted(glob.glob(pat)) if 'quarantine' not in p])


def mcnemar(wins, losses):
    total = wins + losses
    if total == 0:
        return 1.0
    smaller = min(wins, losses)
    return min(1.0, 2 * sum(comb(total, i) for i in range(smaller + 1)) / 2 ** total)


def holm(ps):
    ps = np.asarray(ps, float)
    m = len(ps)
    order = np.argsort(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def gap(fam, left, right, draws=10000, seed=0, margin=2.0):
    a, b = load(fam, left), load(fam, right)
    if a is None or b is None:
        return None
    m = a.merge(b, on=['id', 'seed'], suffixes=('_l', '_r'))
    if m.empty:
        return None
    m['d'] = m.is_correct_l.astype(int) - m.is_correct_r.astype(int)
    per = m.groupby('id').agg(d=('d', 'mean'), calc=('calculator_name_l', 'first'))
    d, calc = per.d.values * 100, per.calc.values
    rng = np.random.default_rng(seed)
    n = len(d)
    obs = d.mean()
    cb = d[rng.integers(0, n, size=(draws, n))].mean(axis=1)
    groups = [d[calc == c] for c in np.unique(calc)]
    k = len(groups)
    clb = np.array([np.concatenate([groups[j] for j in rng.integers(0, k, size=k)]).mean() for _ in range(draws)])
    perm = (d * rng.choice([-1, 1], size=(draws, n))).mean(axis=1)
    p_perm = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (draws + 1)
    wins = int((m.is_correct_l & ~m.is_correct_r).sum())
    losses = int((~m.is_correct_l & m.is_correct_r).sum())
    c90 = np.percentile(cb, [5, 95])
    k90 = np.percentile(clb, [5, 95])
    return dict(family=fam, left=left, right=right, n_cases=n, n_seeds=int(m.seed.nunique()),
                left_acc=round(m.is_correct_l.mean() * 100, 2), right_acc=round(m.is_correct_r.mean() * 100, 2),
                diff_pp=round(obs, 2), wins=wins, losses=losses,
                mcnemar_p=float('%.3g' % mcnemar(wins, losses)), perm_p=round(float(p_perm), 4),
                case95='[%.2f, %.2f]' % tuple(np.percentile(cb, [2.5, 97.5])),
                cluster95='[%.2f, %.2f]' % tuple(np.percentile(clb, [2.5, 97.5])),
                tost2_case=bool(c90[0] > -margin and c90[1] < margin),
                tost2_cluster=bool(k90[0] > -margin and k90[1] < margin),
                spd_case=round(float(max(abs(c90[0]), abs(c90[1]))), 2),
                spd_cluster=round(float(max(abs(k90[0]), abs(k90[1]))), 2))


GAPS = [('one_shot_250', 'one_shot_120'), ('zero_shot', 'one_shot_120'), ('zero_shot', 'one_shot_250'),
        ('one_shot_120', 'a3'), ('one_shot_250', 'a3'), ('zero_shot', 'a3')]


def main():
    rows = [r for fam in FAMILIES for r in [gap(fam, l, rr) for l, rr in GAPS] if r]
    if not rows:
        raise SystemExit('no lenmatch results on disk yet')
    df = pd.DataFrame(rows)
    for fam, g in df.groupby('family', sort=False):
        df.loc[g.index, 'holm_p'] = holm(g.perm_p.values)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(df.to_string(index=False))
    out = sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/note_budget_lenmatch.csv'
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print('wrote', out)


if __name__ == '__main__':
    main()
