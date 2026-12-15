"""Power for the enlarged set from the measured RiskCalcs components (issue #178, second pass; #214).

PR #199 projected the minimum detectable Program-Solve minus Open-book gap for K RiskCalcs
calculators from the 55 MedCalc-Bench calculators' variance components. The M3 pilot (PR #204)
measured the RiskCalcs variances directly: 150 and 300 calculators with one worked-example case
each (calculator and case terms confounded) and a synthetic set with about three cases per
calculator (all three terms identifiable). This script

  * estimates nested method-of-moments components from the case-level result CSVs
    (`prospective_power.components` / `one_case_components`, which subtract the lower-level terms
    before reuse; the raw moments are reported next to them),
  * reports, per family and dataset, the observed gap with its calculator-cluster CI, the sandwich
    MDE80, design effect and n_eff, and a verdict (gap resolved or not at this size),
  * does the same for MedCalc-Bench alone and for MedCalc-Bench and the 150 RiskCalcs calculators
    combined (205 calculator clusters; the combined row answers #178's "combined" item). The
    combined estimand gives every calculator equal weight (see `equal_calc_row`); pooling the case
    rows instead would weigh each MedCalc-Bench calculator (20 cases) 20 times as much as each
    RiskCalcs calculator (one case),
  * projects MDE80 curves: one-case designs from each one-case set (SE^2 = (var_cc + var_seed/s)/K)
    and K x m designs from the synthetic set's three-way split, next to #199's projection,
  * and gives calculators needed for 5 pp, 3 pp and the family's MedCalc gap under each design.

Zero model calls. Usage, from gpt_and_med_lm_evaluation/:
  python analysis/prospective_power_measured.py [--out-dir output/experiments/prospective_power]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import as_frame, paired_gap  # noqa: E402
from prospective_power import FAMILIES, K_GRID, ROOT, Z80, components, mde80_pp, one_case_components, paired_frame, se_pp_one_case  # noqa: E402
from riskcalcs_pilot_gaps import dataset_ids, load_pilot  # noqa: E402

M_GRID = (1, 3, 5, 10)
EQUAL_CALC = 'equal weight per calculator'
EQUAL_SIZES = 'mean over cases (= equal weight per calculator: equal cluster sizes)'
ONE_CASE_SETS = ('riskcalcs_core150', 'riskcalcs_300')
MULTI_CASE_SETS = ('riskcalcs_synth_core150',)


def riskcalcs_frame(dataset, fam):
    """Paired E4 minus A3 frame (id, seed, calc, d) of a RiskCalcs run, or None when the family has no run."""
    root = f'output/experiments/{dataset}_{fam}'; ids = dataset_ids(dataset)
    a, b = load_pilot(root, 'E4', ids), load_pilot(root, 'A3', ids)
    if a is None or b is None:
        return None
    m = as_frame(a).merge(as_frame(b)[['id', 'seed', 'correct']], on=['id', 'seed'], suffixes=('_s', '_r'))
    m['d'] = m.correct_s.astype(bool).astype(int) - m.correct_r.astype(bool).astype(int)
    m['calc'] = m.calculator
    return m


def verdict(lo, hi, gap, mde):
    excludes = lo > 0 or hi < 0
    above = abs(gap) >= mde
    text = ('gap resolved: CI excludes 0 and |gap| >= MDE80' if excludes and above else
            'CI excludes 0 but |gap| < MDE80 (underpowered for this size of effect)' if excludes else
            'not resolved: CI includes 0' + (', |gap| >= MDE80' if above else ', |gap| < MDE80'))
    return excludes, above, text


def gap_row(m, draws):
    """The canonical paired comparison on a paired frame plus the verdict #178 asks for. paired_gap()
    averages over cases, which equals the mean over calculators only when every calculator has the
    same number of cases; use equal_calc_row() otherwise."""
    a = m[['id', 'seed', 'calc']].rename(columns={'calc': 'calculator'}).assign(correct=m.correct_s.values)
    b = m[['id', 'seed', 'calc']].rename(columns={'calc': 'calculator'}).assign(correct=m.correct_r.values)
    g = paired_gap(a, b, draws=draws)
    lo, hi = [float(x) for x in g['cluster95'].strip('[]').split(',')]
    excludes, above, text = verdict(lo, hi, g['diff_pp'], g['mde80_cluster'])
    return dict(n_cases=g['n_cases'], n_seeds=g['n_seeds'], n_calc=g['n_calc'], gap_pp=g['diff_pp'], cluster95=g['cluster95'], perm_p=g['perm_p'],
                mde80_cluster=g['mde80_cluster'], design_effect=g.get('design_effect'), n_eff=g.get('n_eff'), ci_excludes_zero=excludes, gap_at_least_mde80=above, verdict=text)


def equal_calc_row(m, draws, seed=0, strata=None):
    """Equal weight per calculator, for calculator sets of unequal size (issue #178, review of #206).

    Estimand: theta = (1/K) sum_j theta_j, theta_j the calculator's E4 minus A3 difference averaged over
    its cases and seeds (each case first averaged over its seeds). With two sources of K1 and K2
    calculators theta is the fixed-composition average (K1 theta_1 + K2 theta_2) / K.

    Inference resamples whole calculators with equal weight: the percentile CI is from `draws` bootstrap
    means of the K calculator means; perm_p flips the sign of whole calculator means. The SE behind
    MDE80 is the cluster-robust SE of an equal-weight mean, sd(calculator means) / sqrt(K), which for
    equal cluster sizes is exactly paired_gap's se_cl; the bootstrap SE is reported next to it.
    design_effect is the variance ratio Var(theta_hat) / (s^2_case / n), s^2_case the variance of the n
    seed-averaged case differences, so n_eff = n / design_effect is the number of independent cases with
    the same SE; it needs no model and holds for any cluster sizes (weighting and clustering together).
    icc_case_means is the one-way ANOVA ICC of seed-averaged case differences with the unequal-size
    n0 = (N - sum n_j^2 / N) / (K - 1); its within-calculator term comes only from calculators with two or
    more cases. design_effect_icc_model = (N / K^2) sum_j (icc + (1 - icc) / n_j) is what that ICC implies
    for this estimator under one homogeneous random-intercept model (1 + (m - 1) icc when n_j = m).
    `strata` (calculator -> source) adds a bootstrap that resamples within each source, holding the
    composition fixed, as a sensitivity CI. One rng (default_rng(seed)) drives, in order: calculator
    draws, stratified draws, sign flips."""
    y = m.groupby(['calc', 'id']).d.mean() * 100
    c = y.groupby(level='calc').mean(); nj = y.groupby(level='calc').size().reindex(c.index).values
    K, N, cv = len(c), int(nj.sum()), c.values; obs = float(cv.mean())
    rng = np.random.default_rng(seed)
    boot = cv[rng.integers(0, K, size=(draws, K))].mean(axis=1)
    lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    strat95 = None
    if strata is not None:
        lab = c.index.map(strata).values; sb = np.zeros(draws)
        for g in np.unique(lab):
            v = cv[lab == g]; sb += v[rng.integers(0, len(v), size=(draws, len(v)))].sum(axis=1)
        strat95 = '[%.2f, %.2f]' % tuple(np.percentile(sb / K, [2.5, 97.5]))
    perm = (cv * rng.choice([-1, 1], size=(draws, K))).mean(axis=1)
    p_perm = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (draws + 1)
    se = float(cv.std(ddof=1) / np.sqrt(K)); se_iid = float(y.std(ddof=1) / np.sqrt(N))
    deff = (se / se_iid) ** 2
    msb = float((nj * (cv - y.mean()) ** 2).sum() / (K - 1))
    msw = float(((y - y.groupby(level='calc').transform('mean')) ** 2).sum() / (N - K)) if N > K else 0.0
    n0 = (N - (nj ** 2).sum() / N) / (K - 1)
    s2a = max((msb - msw) / n0, 0.0); icc = s2a / (s2a + msw) if s2a + msw > 0 else 0.0
    deff_model = N / K ** 2 * float((icc + (1 - icc) / nj).sum())
    mde = round(Z80 * se, 2); gap = round(obs, 2)
    excludes, above, text = verdict(round(lo, 2), round(hi, 2), gap, mde)
    return dict(n_cases=N, n_seeds=int(m.seed.nunique()), n_calc=K, gap_pp=gap, cluster95='[%.2f, %.2f]' % (lo, hi), perm_p=round(float(p_perm), 4),
                mde80_cluster=mde, design_effect=round(deff, 2), n_eff=int(round(N / deff)), ci_excludes_zero=excludes, gap_at_least_mde80=above, verdict=text,
                se_cluster_pp=round(se, 3), se_boot_pp=round(float(boot.std(ddof=1)), 3), icc_case_means=round(icc, 3),
                design_effect_icc_model=round(deff_model, 2), cluster95_stratified=strat95, gap_pp_case_weighted=round(float(m.d.mean() * 100), 2))


def k_needed_one_case(var_cc, var_seed, s, target):
    return int(np.ceil((var_cc + var_seed / s) * 100 ** 2 * (Z80 / target) ** 2)) if var_cc + var_seed / s > 0 else 0


def k_needed(var_a, var_b, var_e, m, s, target):
    per_k = (var_a + var_b / m + var_e / (m * s)) * 100 ** 2
    return int(np.ceil(per_k * (Z80 / target) ** 2)) if per_k > 0 else 0


def combined_frame(medcalc, core):
    """MedCalc-Bench and RiskCalcs case rows with source-prefixed calculator keys, so a calculator name
    shared by the two sets stays two clusters."""
    cols = ['id', 'seed', 'calc', 'correct_s', 'correct_r', 'd']
    return pd.concat([medcalc[cols].assign(source='medcalc_bench_test'), core[cols].assign(source='riskcalcs_core150')]).assign(
        calc=lambda f: f.source + ':' + f.calc.astype(str), id=lambda f: f.source + ':' + f.id.astype(str))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out-dir', default='output/experiments/prospective_power')
    ap.add_argument('--projected', default='output/experiments/prospective_power/prospective_power_components.csv')
    ap.add_argument('--draws', type=int, default=10000)
    a = ap.parse_args(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    proj = pd.read_csv(a.projected).set_index('family')
    rows, curve = [], []
    for fam in FAMILIES:
        medcalc = paired_frame(ROOT.format(fam=fam)); mc = components(medcalc); medcalc_gap = abs(mc['gap_pp'])
        rows.append(dict(family=fam, dataset='medcalc_bench_test', design='55 calcs x 20 cases', estimand=EQUAL_SIZES, **gap_row(medcalc, a.draws),
                         sd_calc=round(mc['var_calc'] ** 0.5, 3), sd_case=round(mc['var_case'] ** 0.5, 3), sd_seed=round(mc['var_seed'] ** 0.5, 3)))
        core = None
        for ds in ONE_CASE_SETS:
            m = riskcalcs_frame(ds, fam)
            if m is None:
                continue
            oc = one_case_components(m); s = oc['n_seeds']
            r = dict(family=fam, dataset=ds, design=f"{oc['n_calc']} calcs x 1 case", estimand=EQUAL_SIZES, **gap_row(m, a.draws),
                     sd_calc_plus_case=round(oc['var_calc_plus_case'] ** 0.5, 3), sd_seed=round(oc['var_seed'] ** 0.5, 3), raw_sd_calc_means=round(oc['raw_var_calc'] ** 0.5, 3))
            for K in (150, 300, 355):
                r[f'mde80_one_case_at_{K}_calcs'] = round(Z80 * se_pp_one_case(oc['var_calc_plus_case'], oc['var_seed'], K, s), 2)
            r.update(calcs_needed_one_case_5pp=k_needed_one_case(oc['var_calc_plus_case'], oc['var_seed'], s, 5.0),
                     calcs_needed_one_case_3pp=k_needed_one_case(oc['var_calc_plus_case'], oc['var_seed'], s, 3.0),
                     calcs_needed_one_case_medcalc_gap=k_needed_one_case(oc['var_calc_plus_case'], oc['var_seed'], s, medcalc_gap))
            rows.append(r)
            for K in K_GRID:
                curve.append(dict(family=fam, source=f'measured ({ds}, one case per calculator)', n_calc=K, cases_per_calc=1,
                                  mde80_pp=round(Z80 * se_pp_one_case(oc['var_calc_plus_case'], oc['var_seed'], K, s), 2)))
            if ds == 'riskcalcs_core150':
                core = m
        for ds in MULTI_CASE_SETS:
            m = riskcalcs_frame(ds, fam)
            if m is None:
                continue
            c = components(m); s = c['n_seeds']
            r = dict(family=fam, dataset=ds, design=f"{c['n_calc']} calcs x {c['cases_per_calc']:.2f} cases", estimand='mean over cases (1 to 3 cases per calculator)', **gap_row(m, a.draws),
                     sd_calc=round(c['var_calc'] ** 0.5, 3), sd_case=round(c['var_case'] ** 0.5, 3), sd_seed=round(c['var_seed'] ** 0.5, 3),
                     raw_sd_calc_means=round(c['raw_var_calc'] ** 0.5, 3), raw_sd_case_means=round(c['raw_var_case'] ** 0.5, 3),
                     icc=round(c['var_calc'] / (c['var_calc'] + c['var_case'] + c['var_seed']), 3))
            for K, mm in ((300, 1), (300, 3), (300, 5)):
                r[f'mde80_at_{K}_calcs_{mm}_cases'] = round(mde80_pp(c['var_calc'], c['var_case'], c['var_seed'], K, mm, s), 2)
            for mm in (3, 5):
                r[f'calcs_needed_{mm}_cases_5pp'] = k_needed(c['var_calc'], c['var_case'], c['var_seed'], mm, s, 5.0)
                r[f'calcs_needed_{mm}_cases_medcalc_gap'] = k_needed(c['var_calc'], c['var_case'], c['var_seed'], mm, s, medcalc_gap)
            rows.append(r)
            rows.append(dict(family=fam, dataset=ds, design=f"{c['n_calc']} calcs x {c['cases_per_calc']:.2f} cases", estimand=EQUAL_CALC, **equal_calc_row(m, a.draws)))
            for K in K_GRID:
                for mm in M_GRID:
                    curve.append(dict(family=fam, source=f'measured ({ds}, three-way split)', n_calc=K, cases_per_calc=mm,
                                      mde80_pp=round(mde80_pp(c['var_calc'], c['var_case'], c['var_seed'], K, mm, s), 2)))
        if core is not None:
            both = combined_frame(medcalc, core)
            rows.append(dict(family=fam, dataset='medcalc_bench_test + riskcalcs_core150', design='205 calcs (55 x 20 cases + 150 x 1 case)', estimand=EQUAL_CALC,
                             **equal_calc_row(both, a.draws, strata=both.groupby('calc').source.first())))
        if fam in proj.index:
            p = proj.loc[fam]
            for K in K_GRID:
                for mm in M_GRID:
                    curve.append(dict(family=fam, source='projected (#199 corrected, MedCalc-Bench components)', n_calc=K, cases_per_calc=mm,
                                      mde80_pp=round(mde80_pp(p.sd_calc ** 2, p.sd_case ** 2, p.sd_seed ** 2, K, mm, int(p.n_seeds)), 2)))
    table = pd.DataFrame(rows); table.to_csv(out / 'prospective_power_measured.csv', index=False)
    pd.DataFrame(curve).to_csv(out / 'prospective_power_measured_curve.csv', index=False)
    cols = ['family', 'dataset', 'estimand', 'n_calc', 'gap_pp', 'cluster95', 'mde80_cluster', 'n_eff', 'verdict']
    print(table[cols].to_string(index=False))


if __name__ == '__main__':
    main()
