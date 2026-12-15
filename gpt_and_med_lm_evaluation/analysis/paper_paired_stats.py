"""Every paired gap the 4-page paper quotes, with the inference the paper's
Statistics paragraph promises: exact McNemar on the pooled discordant pairs, a
sign-flip permutation p on the seed-averaged per-case differences, a case
bootstrap CI (ids resampled, every seed of a case kept together), a cluster
bootstrap CI over the 55 calculators (20 cases each), Holm and BH within each
family, a TOST verdict at a 3pp margin under both resampling units, the
smallest margin each comparison would pass, and the minimum detectable effect
at 80 percent power under the iid-case and the cluster-robust standard error.
cluster_perm_p is a second sign-flip permutation p that flips whole calculators
(K = 55 on the test set, seed 0, 10,000 draws), the null that matches the
calculator-cluster interval; se_cluster is the unrounded cluster-robust SE.

Zero model calls; reads the per-case CSVs committed under output/experiments.
Standard deviations use ddof=1. Holm and BH are implemented inline so the
script runs in the serving environment, which has neither scipy nor
statsmodels.

paired_gap() is the one bootstrap routine every paired interval in the paper
and the supplement comes from: analysis/calculator_audit.py (S10) and
analysis/review2_breakdown.py (S13) import it rather than resampling on their
own, so a subset interval and a full-set interval differ only in the rows
they are given, never in the routine or the rng.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/paper_paired_stats.py [out.csv]
"""
import sys, glob, numpy as np, pandas as pd
from math import comb
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from formulate_failure_buckets import ARM_METHODS, assert_arm_config

# Columns that record what a run actually did; read alongside the scored rows so
# the arm a directory path claims can be checked against the run's own record.
_CONFIG_COLS = ('entity_mode', 'program_open_book', 'open_book', 'formula_present', 'suppress_formula')
def _usecols(c):
    return c in ('id', 'seed', 'is_correct', 'calculator_name', 'run_id') or c in _CONFIG_COLS
def holm(ps):
    ps=np.asarray(ps,float); m=len(ps); order=np.argsort(ps); adj=np.empty(m); run=0.0
    for r,i in enumerate(order):
        run=max(run, (m-r)*ps[i]); adj[i]=min(1.0,run)
    return adj
def bh(ps):
    ps=np.asarray(ps,float); m=len(ps); order=np.argsort(ps); adj=np.empty(m); prev=1.0
    for r in range(m-1,-1,-1):
        i=order[r]; prev=min(prev, ps[i]*m/(r+1)); adj[i]=prev
    return adj

EXTRA_METHODS = {'AR': 'medcalc_tool_router', 'A2': 'one_shot_cot'}


def result_files(root, arm, leaf):
    """One path per results CSV of an arm and leaf, sorted by timestamp, so a
    seed that appears twice resolves to the later run on drop_duplicates(keep='last').
    Quarantined and *.pre_datefix_backup.csv siblings are never data."""
    m = ARM_METHODS.get(arm) or EXTRA_METHODS[arm]
    ps = sorted(glob.glob(f'{root}/{arm}/test/*/*/{m}/*/{leaf}/results_*.csv'))
    return [p for p in ps if 'quarantine' not in p and not p.endswith('.pre_datefix_backup.csv')]


def load(root, arm, leaf):
    ps = result_files(root, arm, leaf)
    if not ps and leaf != 'all':
        ps = result_files(root, arm, 'all')
    df = pd.concat([pd.read_csv(p, usecols=_usecols) for p in ps])
    assert_arm_config(df, arm, source=f'{root}/{arm}')
    return df.drop_duplicates(['seed','id'], keep='last')

def mcnemar(w, l):
    t = w + l
    if t == 0: return 1.0
    s = min(w, l); return min(1.0, 2*sum(comb(t,i) for i in range(s+1))/2**t)

def covered_ids():
    # The 440 cases whose calculator has a hand-written implementation: the
    # ids every covered_all leaf carries. Gold-Solve is correct on exactly
    # these by construction and on nothing else.
    ids = set()
    for p in glob.glob('output/experiments/medcalc_bench_decomp_ladder_qwen/E1/test/*/*/*/*/covered_all/results_*.csv'):
        ids |= set(pd.read_csv(p, usecols=['id']).id)
    assert len(ids) == 440, len(ids)
    return ids

def variance_components(m):
    """Split the per-(case, seed) difference into calculator, case-within-
    calculator and seed-within-case variance, and turn the calculator share
    into a design effect and an effective sample size. The test set is 55
    calculators at exactly 20 cases, so a large ICC means the case count
    overstates how much independent evidence there is."""
    calc_means = m.groupby('calc').d.mean()
    case_means = m.groupby(['calc', 'id']).d.mean()
    var_calc = float(calc_means.var(ddof=1))
    # One case per calculator (the RiskCalcs pilot) leaves nothing to vary over within a
    # calculator: the case term is then confounded with the calculator term and set to zero
    # here, as the seed term is for a single seed, instead of propagating NaN.
    within = case_means.groupby('calc').var(ddof=1).mean()
    var_case = 0.0 if pd.isna(within) else float(within)
    # A single seed has nothing to vary over within a case: the within-case,
    # across-seed term is exactly zero, not undefined (ddof=1 on n=1 is NaN).
    var_seed = float(m.groupby(['calc', 'id']).d.var(ddof=1).mean()) if m.seed.nunique() > 1 else 0.0
    icc = var_calc / (var_calc + var_case + var_seed)
    per_cluster = m.id.nunique() / m.calc.nunique()
    deff = 1 + (per_cluster - 1) * icc
    return dict(sd_calc=round(var_calc ** 0.5, 3), sd_case=round(var_case ** 0.5, 3), sd_seed=round(var_seed ** 0.5, 3),
                icc=round(icc, 3), design_effect=round(deff, 2), n_eff=int(round(m.id.nunique() / deff)))


def paired_gap(a, b, draws=10000, seed=0):
    """The canonical paired comparison. `a` (solver) and `b` (reference) are
    per-case frames with columns id, seed, calculator, correct; rows are
    joined on (id, seed) and the difference is solver minus reference.

    Returns diff_pp, the case bootstrap CI (ids resampled, every seed of a case
    kept together), the calculator-cluster bootstrap CI (whole calculators
    resampled), the sign-flip permutation p, exact McNemar on the discordant
    pooled pairs, both at 95 and 90, plus the design-effect summary. One rng
    (numpy default_rng(seed)) drives the three resampling passes in a fixed
    order: case draws, cluster draws, sign flips."""
    a = a[['id', 'seed', 'calculator', 'correct']]; b = b[['id', 'seed', 'correct']]
    m = a.merge(b, on=['id', 'seed'], suffixes=('_s', '_r'))
    m['is_correct_s'] = m.correct_s.astype(bool); m['is_correct_r'] = m.correct_r.astype(bool)
    m['d'] = m.is_correct_s.astype(int) - m.is_correct_r.astype(int)
    m['calc'] = m.calculator
    vc = variance_components(m) if m.calc.nunique() > 1 else {}
    per_id = m.groupby('id').agg(d=('d', 'mean'), calc=('calc', 'first'))
    d = per_id.d.values * 100; calc = per_id.calc.values
    rng = np.random.default_rng(seed); n = len(d)
    obs = d.mean()
    # case bootstrap
    idx = rng.integers(0, n, size=(draws, n)); cb = d[idx].mean(axis=1)
    # cluster bootstrap over calculators
    groups = [d[calc == c] for c in np.unique(calc)]; k = len(groups)
    clb = np.empty(draws)
    for i in range(draws):
        pick = rng.integers(0, k, size=k)
        clb[i] = np.concatenate([groups[j] for j in pick]).mean()
    # sign-flip permutation on per-id mean differences
    signs = rng.choice([-1, 1], size=(draws, n)); perm = (d * signs).mean(axis=1)
    p_perm = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (draws + 1)
    w = int((m.is_correct_s & ~m.is_correct_r).sum()); l = int((~m.is_correct_s & m.is_correct_r).sum())
    q = lambda x, lo, hi: (np.percentile(x, lo), np.percentile(x, hi))
    c95, c90 = q(cb, 2.5, 97.5), q(cb, 5, 95); k95, k90 = q(clb, 2.5, 97.5), q(clb, 5, 95)
    c95, c90, k95, k90 = (tuple(float(v) for v in x) for x in (c95, c90, k95, k90))
    sd = d.std(ddof=1); se_iid = sd / np.sqrt(n)
    cm = np.array([g.mean() for g in groups]); cn = np.array([len(g) for g in groups])
    se_cl = np.sqrt(np.sum((cn * (cm - obs))**2) / (n**2) * k / max(k - 1, 1))
    z = 1.959964 + 0.841621
    return dict(n_cases=n, n_seeds=int(m.seed.nunique()), n_calc=k, n_case_seed=int(len(m)),
                solver_acc=round(m.is_correct_s.mean()*100,2), ref_acc=round(m.is_correct_r.mean()*100,2), diff_pp=round(obs,2),
                wins=w, losses=l, mcnemar_p=float("%.3g" % mcnemar(w,l)), perm_p=round(float(p_perm),4),
                case95="[%.2f, %.2f]" % c95, cluster95="[%.2f, %.2f]" % k95,
                case90="[%.2f, %.2f]" % c90, cluster90="[%.2f, %.2f]" % k90,
                tost3_case=bool(c90[0] > -3 and c90[1] < 3), tost3_cluster=bool(k90[0] > -3 and k90[1] < 3),
                spd_case=round(max(abs(c90[0]), abs(c90[1])),2), spd_cluster=round(max(abs(k90[0]), abs(k90[1])),2),
                mde80_iid=round(z*se_iid,2), mde80_cluster=round(z*se_cl,2), **vc)


def cluster_signflip_pvalue(cluster_means, cluster_sizes, obs, draws=10000, seed=0):
    """Two-sided sign-flip permutation p with the calculator, not the case, as the exchangeable unit.

    Under the null each calculator's mean difference is symmetric about zero, so its sign is flipped as a
    whole; the statistic is the case-weighted mean of the flipped calculator means, which equals the
    observed gap when no sign is flipped. With K = 55 calculators the 2**55 assignments are sampled
    (Monte Carlo, `draws` draws, (r + 1) / (draws + 1)) from a fresh generator seeded with `seed`."""
    cm = np.asarray(cluster_means, float); cn = np.asarray(cluster_sizes, float)
    if cm.size == 0:
        return 1.0
    w = cn / cn.sum()
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(draws, cm.size))
    stat = (signs * (w * cm)).sum(axis=1)
    return float((np.sum(np.abs(stat) >= abs(obs) - 1e-12) + 1) / (draws + 1))


def cluster_stats(a, b, draws=10000, seed=0):
    """Calculator-level inference added next to paired_gap() without touching its rng stream or its
    return value (every other analysis script spreads that dict into its own CSV):

      cluster_perm_p  sign-flip permutation p over the K calculators (seed `seed`, `draws` draws)
      se_cluster      the unrounded cluster-robust standard error behind mde80_cluster, so a
                      projection such as calculators needed for a 5 pp MDE is not computed from
                      the two-decimal MDE."""
    a = a[['id', 'seed', 'calculator', 'correct']]; b = b[['id', 'seed', 'correct']]
    m = a.merge(b, on=['id', 'seed'], suffixes=('_s', '_r'))
    m['d'] = m.correct_s.astype(bool).astype(int) - m.correct_r.astype(bool).astype(int)
    per_id = m.groupby('id').agg(d=('d', 'mean'), calc=('calculator', 'first'))
    d = per_id.d.values * 100; calc = per_id.calc.values; n = len(d)
    obs = d.mean()
    groups = [d[calc == c] for c in np.unique(calc)]; k = len(groups)
    cm = np.array([g.mean() for g in groups]); cn = np.array([len(g) for g in groups])
    se_cl = np.sqrt(np.sum((cn * (cm - obs))**2) / (n**2) * k / max(k - 1, 1))
    return dict(cluster_perm_p=round(cluster_signflip_pvalue(cm, cn, obs, draws=draws, seed=seed), 4),
                se_cluster=round(float(se_cl), 6))


def as_frame(df):
    """The (id, seed, is_correct, calculator_name) frame load() returns, in paired_gap()'s columns."""
    return df.rename(columns={'is_correct': 'correct', 'calculator_name': 'calculator'})[['id', 'seed', 'calculator', 'correct']]


def gold_solve(df, covered=None):
    """Gold-Solve (A4) is not a run: exact on the covered ids, abstaining elsewhere,
    on the (id, seed) rows of whatever frame it is paired with."""
    covered = covered_ids() if covered is None else covered
    b = df.copy(); b['correct'] = b.id.isin(covered); return b


def analyse(fam, solver, ref, leaf, draws=10000, seed=0):
    root = f'output/experiments/medcalc_bench_decomp_ladder_{fam}'
    a = as_frame(load(root, solver, leaf))
    b = gold_solve(a) if ref == 'A4' else as_frame(load(root, ref, leaf))
    return dict(family=fam, solver=solver, reference=ref, leaf=leaf, **paired_gap(a, b, draws=draws, seed=seed),
                **cluster_stats(a, b, draws=draws, seed=seed))

PLAN = [('qwen','E5','A3','all'), ('qwen','E5','A4','all'), ('qwen32b','E5','A4','all'), ('qwen','E4','A4','all'), ('qwen32b','E4','A4','all'), ('qwen','E4','A3','all'), ('qwen','E5','E4','all'), ('qwen','E1','A3','all'), ('qwen','E1','A5','all'), ('qwen','E1','AR','all'), ('qwen','E1V','E1','covered_all'),
        ('qwen32b','E5','A3','all'), ('qwen32b','E4','A3','all'), ('qwen32b','E5','E4','all'), ('qwen32b','E1','A3','all'), ('qwen32b','E1','A5','all'), ('qwen32b','E1','AR','all'),
        ('mistral','E4','A3','all'), ('mistral','E4','A3','covered_all'), ('mistral','E4','A5','all'), ('mistral','E1V','E1','covered_all'),
        ('phi35','E4','A3','all'), ('phi35','E4','A3','covered_all'),
        ('qwencoder','E4','A3','all'), ('qwencoder','E1','A3','all'),
        ('llama','E4','A3','all'), ('llama','E1','A3','all'),
        ('qwen72b','E4','A3','all'), ('qwen72b','E1','A3','all'),
        ('medgemma27b','E4','A3','all'), ('medgemma27b','E1','A3','all'),
        ('medgemma4b','E4','A3','all'), ('medgemma4b','E1','A3','all')]


def main(out='output/experiments/paper_paired_stats.csv'):
    rows = [analyse(*p) for p in PLAN]
    df = pd.DataFrame(rows)
    for fam, g in df.groupby('family', sort=False):
        df.loc[g.index, 'holm_p'] = holm(g.perm_p.values)
        df.loc[g.index, 'bh_q'] = bh(g.perm_p.values)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(df.to_string(index=False))
    df.to_csv(out, index=False)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'output/experiments/paper_paired_stats.csv')
