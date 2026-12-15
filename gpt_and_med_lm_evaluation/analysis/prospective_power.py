"""Prospective power for the enlarged test set (issue #178; input to #185 and #177): how small a
Program-Solve minus Open-book gap the design can detect at 80 percent power as a function of the
number of calculators and the number of cases per calculator, using the variance components the
current 55-calculator set already gives. Zero model calls.

The per-(case, seed) paired difference d follows the nested design calculator / case within
calculator / seed within case. The three variances are estimated by method of moments (#214): the
empirical variance of calculator means over m0 cases and s0 seeds is sigma_a^2 + sigma_b^2/m0 +
sigma_e^2/(m0 s0), the within-calculator variance of seed-averaged case means is sigma_b^2 +
sigma_e^2/s0, and the within-case variance across seeds is sigma_e^2; the lower-level terms are
subtracted before the components are reused (`paper_paired_stats.variance_components` reports the raw
moments and is unchanged). For a balanced design of K calculators, m cases each and s seeds,

    SE(K, m, s) = sqrt( sigma_a^2 / K + sigma_b^2 / (K m) + sigma_e^2 / (K m s) )

and the minimum detectable effect at 80 percent power and two-sided alpha 0.05 is 2.80 SE. At the
observed design (K0, m0, s0) this equals the cluster-robust sandwich SE of `paper_paired_stats.paired_gap`
exactly when clusters are balanced, which is the validation below (the earlier version added the
contaminated moments and overstated every calculators-needed figure by 5 to 9 percent). The calculator
term does not shrink with more cases per calculator, which is the design question #185 asked (how many
cases per calculator): past a handful of cases, only more calculators help.

The components are taken from the committed E4 and A3 runs of each family; the assumption carried
into the curve is that new RiskCalcs calculators behave like the 55 MedCalc-Bench ones in these three
variances. `prospective_power_measured.py` replaces them with the RiskCalcs pilot's own.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/prospective_power.py [--out-dir output/experiments/prospective_power]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import as_frame, load, variance_components  # noqa: E402

Z80 = 1.959964 + 0.841621
FAMILIES = {'qwen': 'Qwen2.5-7B', 'qwen32b': 'Qwen2.5-32B-AWQ', 'mistral': 'Mistral-7B-v0.3',
            'phi35': 'Phi-3.5-mini', 'qwencoder': 'Qwen2.5-Coder-7B'}
ROOT = 'output/experiments/medcalc_bench_decomp_ladder_{fam}'
K_GRID = (55, 100, 150, 200, 250, 300, 355)
M_GRID = (1, 2, 5, 10, 20)


def paired_frame(root, solver='E4', ref='A3'):
    a = as_frame(load(root, solver, 'all'))
    b = as_frame(load(root, ref, 'all'))[['id', 'seed', 'correct']]
    m = a.merge(b, on=['id', 'seed'], suffixes=('_s', '_r'))
    m['d'] = m.correct_s.astype(bool).astype(int) - m.correct_r.astype(bool).astype(int)
    m['calc'] = m.calculator
    return m


def components(m):
    """Nested method-of-moments variance components (sigma_a^2 calculator, sigma_b^2 case within
    calculator, sigma_e^2 seed within case), the raw moments they were corrected from, and the observed
    gap in pp. Negative corrected terms are clipped at zero. m0 and s0 are the mean cases per calculator
    and seeds per case of the frame (exact for balanced designs)."""
    calc_means = m.groupby('calc').d.mean()
    case_means = m.groupby(['calc', 'id']).d.mean()
    m0 = float(m.groupby('calc').id.nunique().mean()); s0 = float(m.groupby(['calc', 'id']).seed.nunique().mean())
    raw_var_calc = float(calc_means.var(ddof=1))
    within = case_means.groupby('calc').var(ddof=1).mean()
    raw_var_case = 0.0 if pd.isna(within) else float(within)  # one case per calculator: not identifiable, see one_case_components
    var_seed = float(m.groupby(['calc', 'id']).d.var(ddof=1).mean()) if m.seed.nunique() > 1 else 0.0
    var_case = max(raw_var_case - var_seed / s0, 0.0) if m0 > 1 else 0.0
    var_calc = max(raw_var_calc - var_case / m0 - var_seed / (m0 * s0), 0.0)
    return dict(var_calc=var_calc, var_case=var_case, var_seed=var_seed, raw_var_calc=raw_var_calc, raw_var_case=raw_var_case,
                gap_pp=float(m.d.mean() * 100), n_calc=int(m.calc.nunique()), cases_per_calc=m0, n_seeds=int(m.seed.nunique()))


def one_case_components(m):
    """One case per calculator (the RiskCalcs worked examples): the calculator and case terms are
    confounded, so the method-of-moments split returns their SUM as var_calc_plus_case (the raw
    variance of calculator means minus sigma_e^2/s0) and sigma_e^2 as var_seed. A one-case design with
    K calculators and s seeds then has SE^2 = (var_calc_plus_case + var_seed / s) / K; at s = s0 this is
    the raw variance of calculator means over K."""
    calc_means = m.groupby('calc').d.mean(); s0 = float(m.groupby('calc').seed.nunique().mean())
    raw = float(calc_means.var(ddof=1))
    var_seed = float(m.groupby('calc').d.var(ddof=1).mean()) if m.seed.nunique() > 1 else 0.0
    return dict(var_calc_plus_case=max(raw - var_seed / s0, 0.0), var_seed=var_seed, raw_var_calc=raw,
                gap_pp=float(m.d.mean() * 100), n_calc=int(m.calc.nunique()), n_seeds=int(m.seed.nunique()))


def se_pp_one_case(var_calc_plus_case, var_seed, K, s):
    return 100 * np.sqrt((var_calc_plus_case + var_seed / s) / K)


def se_pp(var_calc, var_case, var_seed, K, m, s):
    return 100 * np.sqrt(var_calc / K + var_case / (K * m) + var_seed / (K * m * s))


def mde80_pp(var_calc, var_case, var_seed, K, m, s):
    return Z80 * se_pp(var_calc, var_case, var_seed, K, m, s)


def calculators_needed(var_calc, var_case, var_seed, target_pp, m, s):
    """Smallest K whose MDE at m cases and s seeds is at or below target_pp. Every variance term
    scales with 1/K, so a finite K always exists; the calculator term sets how fast it grows."""
    per_k = (var_calc + var_case / m + var_seed / (m * s)) * 100 ** 2
    return int(np.ceil(per_k * (Z80 / target_pp) ** 2))


def curve(comp, fam, label):
    rows = []
    for K in K_GRID:
        for m in M_GRID:
            rows.append(dict(family=fam, model=label, n_calc=K, cases_per_calc=m, n_seeds=comp['n_seeds'],
                             total_cases=K * m, mde80_pp=round(mde80_pp(comp['var_calc'], comp['var_case'], comp['var_seed'], K, m, comp['n_seeds']), 2)))
    return rows


def targets(comp, fam, label):
    rows = []
    for target_name, target in (('observed gap', abs(comp['gap_pp'])), ('3 pp', 3.0), ('5 pp', 5.0)):
        for m in (1, 5, 10, 20):
            K = calculators_needed(comp['var_calc'], comp['var_case'], comp['var_seed'], target, m, comp['n_seeds'])
            rows.append(dict(family=fam, model=label, target=target_name, target_pp=round(target, 2), cases_per_calc=m,
                             calculators_needed=K, new_calculators_needed=max(K - 55, 0), total_cases=K * m))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out-dir', default='output/experiments/prospective_power')
    a = ap.parse_args(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    stats = pd.read_csv('output/experiments/paper_paired_stats.csv')
    comp_rows, curve_rows, target_rows = [], [], []
    for fam, label in FAMILIES.items():
        m = paired_frame(ROOT.format(fam=fam))
        comp = components(m)
        vc = variance_components(m)
        model_now = mde80_pp(comp['var_calc'], comp['var_case'], comp['var_seed'], comp['n_calc'], comp['cases_per_calc'], comp['n_seeds'])
        ref = stats[(stats.family == fam) & (stats.solver == 'E4') & (stats.reference == 'A3') & (stats.leaf == 'all')]
        empirical = float(ref.mde80_cluster.iloc[0]) if len(ref) else float('nan')
        share = comp['var_calc'] / (comp['var_calc'] + comp['var_case'] / comp['cases_per_calc'] + comp['var_seed'] / (comp['cases_per_calc'] * comp['n_seeds']))
        icc_pure = comp['var_calc'] / (comp['var_calc'] + comp['var_case'] + comp['var_seed'])
        comp_rows.append(dict(family=fam, model=label, gap_pp=round(comp['gap_pp'], 2), n_calc=comp['n_calc'], cases_per_calc=int(round(comp['cases_per_calc'])),
                              n_seeds=comp['n_seeds'], sd_calc=round(comp['var_calc'] ** 0.5, 3), sd_case=round(comp['var_case'] ** 0.5, 3), sd_seed=round(comp['var_seed'] ** 0.5, 3),
                              icc=round(icc_pure, 3), raw_sd_calc_means=vc['sd_calc'], raw_sd_case_means=vc['sd_case'], raw_icc=vc['icc'],
                              design_effect=vc['design_effect'], calc_share_of_se2_now=round(share, 3),
                              mde80_model_now=round(model_now, 2), mde80_cluster_empirical=round(empirical, 2),
                              mde80_at_355_calcs_5_cases=round(mde80_pp(comp['var_calc'], comp['var_case'], comp['var_seed'], 355, 5, comp['n_seeds']), 2),
                              mde80_at_55_calcs_100_cases=round(mde80_pp(comp['var_calc'], comp['var_case'], comp['var_seed'], 55, 100, comp['n_seeds']), 2)))
        curve_rows += curve(comp, fam, label); target_rows += targets(comp, fam, label)
    pd.DataFrame(comp_rows).to_csv(out / 'prospective_power_components.csv', index=False)
    pd.DataFrame(curve_rows).to_csv(out / 'prospective_power_curve.csv', index=False)
    pd.DataFrame(target_rows).to_csv(out / 'prospective_power_targets.csv', index=False)
    print(pd.DataFrame(comp_rows).to_string(index=False))
    t = pd.DataFrame(target_rows); print(t[t.cases_per_calc.isin([5, 20])].to_string(index=False))


if __name__ == '__main__':
    main()
