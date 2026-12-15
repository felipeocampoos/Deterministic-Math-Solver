"""The three-way router the conclusion proposes, assembled offline from the committed per-case
CSVs: a verified library where one exists, program generation where it does not, and explicit
abstention where neither is reliable. No model calls, no cluster. Issue #179 (plan M4).

Policy, per (case, seed), in tiers of rising risk:

  T0  library     the calculator is one of the 22 the hand-written library implements.
                  Variant "gold": Gold-Solve (A4), the library on the gold variables, exact by audit.
                  Variant "extract": Extract-Solve (A5), the library on the model's own extraction;
                  where A5 abstains (invalid extraction) the case falls through to the program tiers.
  T1  agree       Program-Solve (E4) returned a valid value and Open-book arithmetic (A3), the same
                  model on the same inputs, agrees with it: within the benchmark's own tolerance for
                  decimals (5 percent, each inside the other's band), exactly for integers and dates.
  T2  disagree    E4 returned a valid value and A3 disagrees.
  T3  abstain     E4 returned no valid value (no program, sandbox rejection, raised error, time-out,
                  wrong return kind, unreadable). Arithmetic alone is not trusted here.

Operating points are cumulative: C0 answers T0 only; C1 adds T1; C2 adds T2 (this is the Gold-first
hybrid of the supplement with abstention where the program fails); C3 answers T3 with Open-book
arithmetic, so coverage is complete. For every point the script reports coverage, selective
accuracy (on answered rows), full-set accuracy (an abstention counts as wrong), the mean number of
model calls per case read from the rows' own llm_call_count, and calculator-cluster bootstrap
intervals (whole calculators resampled, seeds kept together, 10,000 draws, numpy default_rng(0)).

The agreement signal costs one extra call per uncovered case and uses runs the project already has;
whether it separates risk is an empirical question the output answers (accuracy of T1 against T2).
Paired full-set comparisons against the single arms and the Gold-first hybrid reuse
analysis/paper_paired_stats.paired_gap, the paper's one bootstrap.

A finer curve, exploratory: inside T1 and T2 the rows are ordered by how many of the other four
seeds' Program-Solve answers agree with this seed's (4 down to 0, leave-one-seed-out, so a row never
votes for itself). This uses runs the project already has but would cost five program calls per case
to deploy, so it is reported as a ranking signal, not as the router's operating cost.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/router_three_way.py [out_dir]
writes router_operating_points.csv, router_tiers.csv, router_vs_arms.csv and
router_risk_coverage.csv under out_dir (default output/experiments/router/), one block per checkpoint
in LABELS whose directory holds E4, A3 and A5 results on the test set (families_with_a5).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paper_paired_stats import result_files, covered_ids, paired_gap  # noqa: E402
import outcome_taxonomy as tax  # noqa: E402

FAMS = {'qwen': 'Qwen2.5-7B', 'qwen32b': 'Qwen2.5-32B-AWQ', 'mistral': 'Mistral-7B-v0.3', 'phi35': 'Phi-3.5-mini'}
# The nine open-weight checkpoints. The router runs on every one whose directory holds Program-Solve,
# Open-book arithmetic and Extract-Solve results on the test set (families_with_a5); gpt-oss-120b
# runs at a different program-token budget and is reported separately.
LABELS = {**FAMS, 'qwencoder': 'Qwen2.5-Coder-7B', 'qwen72b': 'Qwen2.5-72B-AWQ', 'llama': 'Llama-3.1-8B',
          'medgemma4b': 'MedGemma-4B', 'medgemma27b': 'MedGemma-27B'}
TIERS = ['T0', 'T1', 'T2', 'T3']
POINTS = {'C0': ['T0'], 'C1': ['T0', 'T1'], 'C2': ['T0', 'T1', 'T2'], 'C3': ['T0', 'T1', 'T2', 'T3']}
TOL = 0.05
ZERO_ABS_TOL = 0.05   # a relative band has no width at zero; near-zero pairs use this absolute band
INT_EPS = 1e-9        # integer agreement is equality up to float noise, never equality after rounding
EXTRA = ['normalized_prediction', 'llm_call_count']


def root(fam):
    return f'output/experiments/medcalc_bench_decomp_ladder_{fam}'


def families_with_a5(labels=LABELS):
    """The checkpoints, in LABELS order, with E4, A3 and A5 results on the full test set."""
    return [f for f in labels if all(result_files(root(f), arm, 'all') for arm in ('E4', 'A3', 'A5'))]


def load(fam, arm):
    d = tax.read_rows(result_files(root(fam), arm, 'all'), extra_cols=EXTRA)
    d['outcome'] = tax.outcome(d)
    d['valid'] = ~d.outcome.isin(tax.NO_ANSWER)
    for col in ('llm_call_count', 'normalized_prediction'):
        if col not in d:
            d[col] = np.nan
    return d


def _num(s):
    return pd.to_numeric(s, errors='coerce')


def agree(a, b, output_type):
    """Does prediction b agree with prediction a? Decimals when each lies inside the other's
    5 percent band (so the test is symmetric and no looser than the benchmark's). A relative band
    has no width when one side is exactly zero, and no relative rule can ever pass such a pair, so
    those pairs use an absolute band of ZERO_ABS_TOL instead (0 against 0.001 agrees, 0 against 0.5
    does not). On the committed runs 97 decimal pairs have exactly one side at zero; two of them (7B,
    nonzero side 0.00045) move to agreement under this rule, the other 95 have the nonzero side at
    0.201 or more and stay disagreements. Integers must be equal within INT_EPS, never after
    rounding: MedCalc-Bench labels Wells' Criteria for Pulmonary Embolism `integer` although its
    scores step by 0.5, and round-half-to-even sends both 1.5 (low risk) and 2.5 (moderate risk) to
    2. Dates and gestational ages as normalized strings. Missing on either side is disagreement."""
    a = pd.Series(a).reset_index(drop=True); b = pd.Series(b).reset_index(drop=True)
    t = pd.Series(output_type).reset_index(drop=True)
    out = np.zeros(len(a), dtype=bool)
    num = t.isin(['decimal', 'integer']).values
    fa, fb = _num(a[num]), _num(b[num])
    dec = t[num] == 'decimal'
    lo = np.minimum(fa.abs(), fb.abs())
    close = np.where(lo > 0, (fa - fb).abs() <= TOL * lo, (fa - fb).abs() <= ZERO_ABS_TOL)
    exact = (fa - fb).abs() <= INT_EPS
    out[num] = (np.where(dec.values, np.asarray(close, bool), exact.values) & fa.notna().values & fb.notna().values)
    dt = ~num
    out[dt] = ((a[dt].astype(str).str.strip() == b[dt].astype(str).str.strip()) & a[dt].notna() & b[dt].notna()).values
    return out


def assemble(e4, a3, lib, cov, variant):
    """One row per (case, seed): tier, whether the router answers at each point, and whether the
    answer it gives is correct. `lib` is A5 for the extract variant and ignored for gold."""
    m = e4.merge(a3[['id', 'seed', 'is_correct', 'normalized_prediction', 'llm_call_count']],
                 on=['id', 'seed'], suffixes=('', '_a3'))
    assert len(m) == len(e4), 'E4 and A3 rows do not pair one to one'
    r = m[['id', 'seed', 'calculator_name', 'output_type']].copy()
    r['covered'] = r.id.isin(cov)
    if variant == 'gold':
        r['lib_answers'] = r.covered
        r['lib_correct'] = r.covered
        r['lib_calls'] = 0.0
    else:
        l = lib[['id', 'seed', 'is_correct', 'valid', 'llm_call_count']].rename(
            columns={'is_correct': 'lib_correct', 'valid': 'lib_answers', 'llm_call_count': 'lib_calls'})
        r = r.merge(l, on=['id', 'seed'], how='left')
        # after a left merge these are object columns holding True, False and NaN; eq(True) maps NaN
        # to False without the pandas silent-downcasting FutureWarning that fillna(False) raises
        r['lib_answers'] = r.lib_answers.eq(True) & r.covered
        r['lib_correct'] = r.lib_correct.eq(True) & r.lib_answers
        r['lib_calls'] = r.lib_calls.fillna(0.0)
    r['prog_valid'] = m.valid.values
    r['prog_correct'] = m.is_correct.values.astype(bool)
    r['arith_correct'] = m.is_correct_a3.values.astype(bool)
    r['agree'] = agree(m.normalized_prediction.values, m.normalized_prediction_a3.values, m.output_type.values)
    r['prog_calls'] = _num(m.llm_call_count).fillna(1.0).values
    r['arith_calls'] = _num(m.llm_call_count_a3).fillna(1.0).values
    tier = np.where(r.lib_answers, 'T0', np.where(~r.prog_valid, 'T3', np.where(r.agree, 'T1', 'T2')))
    r['tier'] = tier
    # the answer each tier gives, and its correctness
    r['tier_correct'] = np.select([tier == 'T0', tier == 'T1', tier == 'T2'],
                                  [r.lib_correct, r.prog_correct, r.prog_correct], r.arith_correct)
    # calls spent to reach the decision: library call where it ran, then program and arithmetic
    # for every uncovered case (the agreement signal needs both)
    r['calls'] = r.lib_calls + np.where(r.lib_answers, 0.0, r.prog_calls + r.arith_calls)
    return r


def cluster_ci(answered, correct, calc, draws=10000, seed=0):
    """Calculator-cluster bootstrap of a selective accuracy: whole calculators resampled, every
    seed of a case travelling with it. Returns the percentile 95 percent interval."""
    df = pd.DataFrame(dict(a=answered.astype(float), c=correct.astype(float), k=calc))
    g = df.groupby('k').agg(a=('a', 'sum'), c=('c', 'sum'))
    a, c = g.a.values, g.c.values
    rng = np.random.default_rng(seed); k = len(a)
    idx = rng.integers(0, k, size=(draws, k))
    num = c[idx].sum(axis=1); den = a[idx].sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        acc = np.where(den > 0, num / den, np.nan)
    return float(np.nanpercentile(acc, 2.5)), float(np.nanpercentile(acc, 97.5))


def operating_points(r, fam, variant):
    rows = []
    for name, tiers in POINTS.items():
        answered = r.tier.isin(tiers)
        correct = answered & r.tier_correct
        cov = 100 * answered.mean()
        sel = 100 * correct.sum() / max(answered.sum(), 1)
        lo, hi = cluster_ci(answered, correct, r.calculator_name.values)
        flo, fhi = cluster_ci(np.ones(len(r), bool), correct, r.calculator_name.values)
        rows.append(dict(family=fam, variant=variant, point=name, tiers='+'.join(tiers),
                         n_case_seed=int(len(r)), coverage_pct=round(cov, 2),
                         selective_acc=round(sel, 2), selective_ci95=f'[{100*lo:.2f}, {100*hi:.2f}]',
                         full_acc=round(100 * correct.mean(), 2), full_ci95=f'[{100*flo:.2f}, {100*fhi:.2f}]',
                         calls_per_case=round(float(r.calls.mean()), 2)))
    return rows


def tier_rows(r, fam, variant):
    rows = []
    for t in TIERS:
        s = r[r.tier == t]
        if s.empty:
            continue
        lo, hi = cluster_ci(np.ones(len(s), bool), s.tier_correct.values, s.calculator_name.values)
        rows.append(dict(family=fam, variant=variant, tier=t, n_case_seed=int(len(s)),
                         share_pct=round(100 * len(s) / len(r), 2),
                         acc_of_tier_answer=round(100 * s.tier_correct.mean(), 2), ci95=f'[{100*lo:.2f}, {100*hi:.2f}]',
                         prog_acc=round(100 * s.prog_correct.mean(), 2), arith_acc=round(100 * s.arith_correct.mean(), 2),
                         n_calculators=int(s.calculator_name.nunique())))
    return rows


def seed_consistency(e4):
    """For every (case, seed): the number of the other seeds whose normalized Program-Solve answer
    agrees with this seed's, by the same rule as `agree`. Invalid answers never agree."""
    cols = ['id', 'seed', 'output_type', 'normalized_prediction', 'valid']
    a = e4[cols].merge(e4[cols], on=['id', 'output_type'], suffixes=('', '_o'))
    a = a[a.seed != a.seed_o]
    ok = agree(a.normalized_prediction.values, a.normalized_prediction_o.values, a.output_type.values)
    a['ok'] = ok & a.valid.values & a.valid_o.values
    return a.groupby(['id', 'seed']).ok.sum().rename('n_other_agree').reset_index()


def risk_coverage(r, consistency, fam, variant):
    """Cumulative operating points ordered by tier, then by cross-seed consistency inside T1 and T2.
    `consistency` is seed_consistency(e4), computed once per family."""
    k = r.merge(consistency, on=['id', 'seed'], how='left')
    k['n_other_agree'] = k.n_other_agree.fillna(0).astype(int)
    order = [('T0', None)] + [('T1', n) for n in (4, 3, 2, 1, 0)] + [('T2', n) for n in (4, 3, 2, 1, 0)] + [('T3', None)]
    answered = np.zeros(len(k), bool); rows = []
    for tier, n in order:
        sel = (k.tier == tier) if n is None else ((k.tier == tier) & (k.n_other_agree == n))
        if not sel.any():
            continue
        answered = answered | sel.values
        correct = answered & k.tier_correct.values
        lo, hi = cluster_ci(answered, correct, k.calculator_name.values, draws=2000)
        rows.append(dict(family=fam, variant=variant, tier=tier, other_seeds_agree=('' if n is None else n),
                         rows_added=int(sel.sum()), acc_of_added=round(100 * k.tier_correct[sel].mean(), 2),
                         coverage_pct=round(100 * answered.mean(), 2), selective_acc=round(100 * correct.sum() / answered.sum(), 2),
                         selective_ci95=f'[{100*lo:.2f}, {100*hi:.2f}]'))
    return rows


def frame(ids, seeds, calc, correct):
    return pd.DataFrame(dict(id=ids, seed=seeds, calculator=calc, correct=np.asarray(correct, bool)))


def comparisons(r, e4, a3, cov, fam, variant):
    """Paired full-set gaps, abstention counted wrong: the router at C2 and C3 against Program-Solve,
    Open-book arithmetic and the Gold-first hybrid (library on its 440, Program-Solve elsewhere)."""
    base = dict(ids=r.id.values, seeds=r.seed.values, calc=r.calculator_name.values)
    refs = {'E4 Program-Solve': frame(**base, correct=r.prog_correct),
            'A3 Open-book arithmetic': frame(**base, correct=r.arith_correct),
            'Gold-first + Program-Solve': frame(**base, correct=r.covered | r.prog_correct)}
    rows = []
    for name, tiers in [('C2', POINTS['C2']), ('C3', POINTS['C3'])]:
        rc = frame(**base, correct=r.tier.isin(tiers) & r.tier_correct)
        for ref, rf in refs.items():
            if (rc.correct.values == rf.correct.values).all():
                # C2 in the gold variant is the Gold-first hybrid itself: same answers on every row.
                rows.append(dict(family=fam, variant=variant, point=name, reference=ref, router_acc=round(100 * rc.correct.mean(), 2),
                                 ref_acc=round(100 * rf.correct.mean(), 2), diff_pp=0.0, cluster95='identical by construction',
                                 case95='identical by construction', perm_p=np.nan, n_calc=int(rc.calculator.nunique())))
                continue
            g = paired_gap(rc, rf)
            rows.append(dict(family=fam, variant=variant, point=name, reference=ref, router_acc=g['solver_acc'],
                             ref_acc=g['ref_acc'], diff_pp=g['diff_pp'], cluster95=g['cluster95'], case95=g['case95'],
                             perm_p=g['perm_p'], n_calc=g['n_calc']))
    return rows


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/router'); out.mkdir(parents=True, exist_ok=True)
    cov = covered_ids()
    pts, tiers, comps, curve = [], [], [], []
    for fam in families_with_a5():
        e4, a3, a5 = load(fam, 'E4'), load(fam, 'A3'), load(fam, 'A5')
        assert e4.seed.nunique() == 5 and len(e4) == 5500, (fam, 'E4', e4.seed.nunique(), len(e4))
        consistency = seed_consistency(e4)
        for variant in ('gold', 'extract'):
            r = assemble(e4, a3, a5, cov, variant)
            pts += operating_points(r, fam, variant)
            tiers += tier_rows(r, fam, variant)
            comps += comparisons(r, e4, a3, cov, fam, variant)
            curve += risk_coverage(r, consistency, fam, variant)
    pd.DataFrame(curve).to_csv(out / 'router_risk_coverage.csv', index=False)
    pd.DataFrame(pts).to_csv(out / 'router_operating_points.csv', index=False)
    pd.DataFrame(tiers).to_csv(out / 'router_tiers.csv', index=False)
    pd.DataFrame(comps).to_csv(out / 'router_vs_arms.csv', index=False)
    print(pd.DataFrame(pts).to_string(index=False))
    print(pd.DataFrame(tiers).to_string(index=False))
    print(pd.DataFrame(comps)[['family', 'variant', 'point', 'reference', 'router_acc', 'ref_acc', 'diff_pp', 'cluster95']].to_string(index=False))


if __name__ == '__main__':
    main()
