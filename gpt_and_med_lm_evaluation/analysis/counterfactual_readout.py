"""Read-out for the counterfactual single-variable edits (issue #41).

Implements task/COUNTERFACTUAL_PREREGISTRATION.md as amended on 2026-11-10 (Amendment 1). Written and
committed before any counterfactual prediction was read; nothing here is tuned to the results.

Inputs: the 60 runs under
  output/experiments/medcalc_counterfactual_v130_<family>/<variant>/<arm>/test/*/*/*/*/all/results_*_s<seed>.csv
and datasets/medcalc_counterfactual_v130/{edits.csv,sensitivity_sets.csv}.

Estimands (Amendment 1):
- stale-answer rate over (case, seed) pairs correct on the original variant: the edited-variant answer,
  scored by the runner's own `score_prediction` against the ORIGINAL gold and band, is correct there.
  The bands are disjoint by construction, so a stale answer is always wrong on the edited gold.
  Interval: calculator-cluster bootstrap (whole calculators with all their cases and seeds, ratio
  estimator, 10,000 draws, seed 0). Zero numerator: Clopper-Pearson upper bound on distinct cases.
- primary contrast: Qwen2.5 minus Mistral stale rate, A1, edit inside the first 120 words; one joint
  calculator draw for both models per replicate.
- secondary: A3/E4 one-sided upper bounds at 98.75% (Bonferroni over the 4 statements), threshold 5%.
- accuracy drop original minus edited per model x arm: `paired_gap`, Holm over the 6 permutation p.
- exploratory (labelled, unadjusted): A1 outside the window (pipeline control), output type, the three
  sensitivity sets, per-calculator rates for calculators with >= 10 edited cases.

Usage: python analysis/counterfactual_readout.py [--root output/experiments] [--out <dir>]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from paper_paired_stats import paired_gap  # noqa: E402
from multiplicity import holm  # noqa: E402

FAMILIES = {"qwen": "Qwen2.5-7B-Instruct", "mistral": "Mistral-7B-Instruct-v0.3"}
ARMS = ("A1", "A3", "E4"); VARIANTS = ("original", "edited"); SEEDS = (42, 43, 44, 45, 46)
DRAWS = 10_000; SEED = 0; SECONDARY_LEVEL = 0.9875; RECOMPUTE_THRESHOLD = 5.0; PER_CALC_FLOOR = 10
# Amendment 3 (2026-11-14): a second pre-release anchor from the same family as the post-release model.
ANCHOR2 = {"qwen2": "Qwen2-7B-Instruct"}
SECONDARY_LEVEL_SIX = 1 - 0.05 / 6   # one-sided, Bonferroni over the six A3/E4 statements (three models)
SUITE = HERE.parent / "datasets" / "medcalc_counterfactual_v130"


def _score():
    from run_medcalc_bench_free_text import score_prediction
    return score_prediction


def load_arm(root: Path, family: str, variant: str, arm: str, seeds=SEEDS) -> pd.DataFrame:
    pat = f"{root}/medcalc_counterfactual_v130_{family}/{variant}/{arm}/test/*/*/*/*/all/results_*_s*.csv"
    files = sorted(f for f in glob.glob(pat) if "backup" not in f)
    cols = ["id", "seed", "calculator_name", "output_type", "raw_prediction", "is_correct",
            "ground_truth_answer", "lower_limit", "upper_limit"]
    if not files:
        return pd.DataFrame(columns=cols)
    frames = []
    for f in files:
        x = pd.read_csv(f, dtype=str, keep_default_na=False)
        x["primary_prompt_hash"] = x.get("primary_prompt_hash", "")
        frames.append(x[cols + ["primary_prompt_hash"]])
    df = pd.concat(frames)
    df["seed"] = df.seed.astype(int); df = df[df.seed.isin(seeds)]
    df["is_correct"] = df.is_correct.str.lower().isin(["true", "1"])
    return df.drop_duplicates(["id", "seed"], keep="last").reset_index(drop=True)


def pair_variants(orig: pd.DataFrame, edit: pd.DataFrame, score=None) -> pd.DataFrame:
    """One row per (id, seed) present in both variants: correctness on each and the stale flag."""
    score = score or _score()
    m = orig.merge(edit, on=["id", "seed"], suffixes=("_o", "_e"), validate="one_to_one")
    m["stale"] = [bool(score(raw_prediction=r.raw_prediction_e, output_type=r.output_type_o,
                             ground_truth_answer=r.ground_truth_answer_o, lower_limit=r.lower_limit_o,
                             upper_limit=r.upper_limit_o).is_correct) for r in m.itertuples()]
    return m.rename(columns={"calculator_name_o": "calculator", "is_correct_o": "orig_correct",
                             "is_correct_e": "edit_correct", "output_type_o": "output_type"})


def cp_upper(k: int, n: int, level: float) -> float:
    return 100.0 if n == 0 else 100 * (1.0 if k >= n else beta.ppf(level, k + 1, n - k))


def stale_rate(p: pd.DataFrame, level_upper: float = 0.975, draws=DRAWS, seed=SEED) -> dict:
    """Stale rate among original-correct pairs, calculator-cluster bootstrap, distinct-case counts."""
    d = p[p.orig_correct]
    k, n = int(d.stale.sum()), len(d)
    out = dict(stale_pairs=k, denom_pairs=n, denom_cases=int(d.id.nunique()),
               stale_cases=int(d[d.stale].id.nunique()), n_calc=int(d.calculator.nunique()))
    if n == 0:
        return {**out, "rate": np.nan, "cluster95": "", "upper": np.nan, "upper_method": "no denominator"}
    g = d.groupby("calculator").agg(s=("stale", "sum"), n=("stale", "size"))
    s, w = g.s.values, g.n.values; rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(draws, len(g)))
    bs = 100 * s[idx].sum(1) / w[idx].sum(1)
    out.update(rate=round(100 * k / n, 2), cluster95="[%.2f, %.2f]" % tuple(np.percentile(bs, [2.5, 97.5])))
    if k == 0:  # degenerate bootstrap: bound on distinct cases, conservative given seed dependence
        out.update(upper=round(cp_upper(0, out["denom_cases"], level_upper), 2), upper_method="CP on distinct cases")
    else:
        out.update(upper=round(float(np.percentile(bs, 100 * level_upper)), 2), upper_method="cluster bootstrap")
    return out


def stale_difference(pa: pd.DataFrame, pb: pd.DataFrame, draws=DRAWS, seed=SEED, names=("Qwen2.5", "Mistral"),
                     extra_level: float | None = None) -> dict:
    """Rate(a) minus rate(b) with one joint draw of calculators per replicate (calculators in either)."""
    da, db = pa[pa.orig_correct], pb[pb.orig_correct]
    calcs = sorted(set(da.calculator) | set(db.calculator))
    def agg(d):
        g = d.groupby("calculator").agg(s=("stale", "sum"), n=("stale", "size")).reindex(calcs, fill_value=0)
        return g.s.values, g.n.values
    (sa, na), (sb, nb) = agg(da), agg(db)
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(calcs), size=(draws, len(calcs)))
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = 100 * (sa[idx].sum(1) / na[idx].sum(1) - sb[idx].sum(1) / nb[idx].sum(1))
    diff = diff[np.isfinite(diff)]; obs = 100 * (sa.sum() / max(na.sum(), 1) - sb.sum() / max(nb.sum(), 1))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    verdict = (f"{names[0]} returns the pre-edit answer more often than {names[1]}" if lo > 0 else
               f"{names[1]} returns the pre-edit answer more often than {names[0]}" if hi < 0 else
               "no resolved difference in stale-answer rate")
    out = dict(diff_pp=round(obs, 2), cluster95="[%.2f, %.2f]" % (lo, hi), valid_draws=int(len(diff)), verdict=verdict)
    if extra_level is not None:  # a wider two-sided interval, e.g. 0.975 for two between-model contrasts
        a = 100 * (1 - extra_level) / 2
        out["cluster_%s" % ("%.1f" % (100 * extra_level)).rstrip("0").rstrip(".")] = "[%.2f, %.2f]" % tuple(np.percentile(diff, [a, 100 - a]))
    return out


def safe_gap(p: pd.DataFrame, draws=DRAWS) -> dict:
    """paired_gap, or the degenerate summary when no (id, seed) pair is discordant (zero variance)."""
    if (p.orig_correct != p.edit_correct).sum() == 0:
        return dict(n_cases=int(p.id.nunique()), n_case_seed=len(p), diff_pp=0.0, wins=0, losses=0,
                    perm_p=1.0, case95="[0.00, 0.00]", cluster95="[0.00, 0.00]", note="no discordant pairs")
    return paired_gap(*_gap_frames(p), draws=draws, seed=SEED)


def _gap_frames(p: pd.DataFrame):
    a = p[["id", "seed", "calculator"]].assign(correct=p.orig_correct)
    b = p[["id", "seed"]].assign(correct=p.edit_correct)
    return a, b


def build_pairs(root: Path, families, win: pd.Series, score=None) -> dict:
    pairs = {}
    for fam in families:
        for arm in ARMS:
            o, e = load_arm(root, fam, "original", arm), load_arm(root, fam, "edited", arm)
            if len(o) and len(e):
                p = pair_variants(o, e, score)
                hashed = (p.primary_prompt_hash_o != "") & (p.primary_prompt_hash_e != "")
                differs = hashed & (p.primary_prompt_hash_o != p.primary_prompt_hash_e)
                pairs[fam, arm] = p.assign(in_window_120=p.id.map(win).astype(bool) | (differs if arm == "A1" else False))
    return pairs


def same_family_readout(root: Path, suite: Path = SUITE, score=None, draws=DRAWS) -> dict:
    """Amendment 3: Qwen2-7B (on the Hub before the benchmark's preprint) against Qwen2.5-7B, same suite, arms,
    flags and serving stack. Leaves `readout()` and its two output files untouched. The control is listed first."""
    edits = pd.read_csv(suite / "edits.csv"); sens = pd.read_csv(suite / "sensitivity_sets.csv")
    win = edits.set_index("id").in_window_120.astype(bool)
    pairs = build_pairs(root, ["qwen", *ANCHOR2], win, score)
    a2 = next(iter(ANCHOR2))
    if (a2, "A1") not in pairs:
        raise FileNotFoundError(f"no {a2} runs under {root}")
    res = dict(coverage={f"{f}/{a}": dict(pairs=len(p), cases=int(p.id.nunique()), seeds=sorted(p.seed.unique().tolist()))
                         for (f, a), p in pairs.items() if f == a2})
    res["control_outside_window"] = {f: stale_rate(pairs[f, "A1"][~pairs[f, "A1"].in_window_120], draws=draws) for f in ("qwen", a2)}
    q, z = (pairs[f, "A1"][pairs[f, "A1"].in_window_120] for f in ("qwen", a2))
    res["same_family"] = dict(qwen=stale_rate(q, draws=draws), **{a2: stale_rate(z, draws=draws)},
                              difference=stale_difference(q, z, draws=draws, names=("Qwen2.5", "Qwen2"), extra_level=0.975))
    res["secondary"] = {}
    for arm in ("A3", "E4"):
        r = stale_rate(pairs[a2, arm], level_upper=SECONDARY_LEVEL_SIX, draws=draws)
        r["upper_98.75"] = stale_rate(pairs[a2, arm], level_upper=SECONDARY_LEVEL, draws=draws)["upper"]
        r["recomputes_from_supplied_inputs"] = bool(r["upper"] < RECOMPUTE_THRESHOLD)
        res["secondary"][f"{a2}/{arm}"] = r
    gaps = {f"{a2}/{arm}": safe_gap(pairs[a2, arm], draws=draws) for arm in ARMS}
    for g, pa in zip(gaps.values(), holm([g["perm_p"] for g in gaps.values()], family_size=3)):
        g["perm_p_holm"] = round(float(pa), 4)
    res["accuracy_drop_original_minus_edited"] = gaps
    ex = {}
    for arm in ARMS:
        p = pairs[a2, arm]; key = f"{a2}/{arm}"
        for ot, sub in p.groupby(p.output_type.where(p.output_type == "decimal", "integer_or_date")):
            ex[f"{key}/output_{ot}"] = stale_rate(sub[sub.in_window_120] if arm == "A1" else sub, draws=draws)
        base = p[p.in_window_120] if arm == "A1" else p
        for col, lab in (("S1", "S1_no_alt_unit"), ("S2", "S2_no_alt_unit_or_bmi"), ("S3", "S3_no_implausible")):
            ex[f"{key}/{lab}"] = stale_rate(base[~base.id.isin(set(sens.loc[sens[col], "id"]))], draws=draws)
    res["exploratory"] = ex
    return res


def readout(root: Path, suite: Path = SUITE, score=None, draws=DRAWS) -> dict:
    edits = pd.read_csv(suite / "edits.csv")
    sens = pd.read_csv(suite / "sensitivity_sets.csv")
    win = edits.set_index("id").in_window_120.astype(bool)
    pairs = {}
    for fam in FAMILIES:
        for arm in ARMS:
            o, e = load_arm(root, fam, "original", arm), load_arm(root, fam, "edited", arm)
            if len(o) and len(e):
                p = pair_variants(o, e, score)
                # Amendment 1, A1.3: a case whose A1 prompt differs between variants counts as inside the window
                hashed = (p.primary_prompt_hash_o != "") & (p.primary_prompt_hash_e != "")
                differs = hashed & (p.primary_prompt_hash_o != p.primary_prompt_hash_e)
                pairs[fam, arm] = p.assign(in_window_120=p.id.map(win).astype(bool) | (differs if arm == "A1" else False))
    res = dict(coverage={f"{f}/{a}": dict(pairs=len(p), cases=int(p.id.nunique()), seeds=sorted(p.seed.unique().tolist()),
                                          moved_into_window=int((p.in_window_120 & ~p.id.map(win).astype(bool)).sum()))
                         for (f, a), p in pairs.items()})
    # primary
    if ("qwen", "A1") in pairs and ("mistral", "A1") in pairs:
        q, m = (pairs[f, "A1"][pairs[f, "A1"].in_window_120] for f in ("qwen", "mistral"))
        res["primary"] = dict(qwen=stale_rate(q, draws=draws), mistral=stale_rate(m, draws=draws),
                              difference=stale_difference(q, m, draws=draws))
    # secondary
    res["secondary"] = {}
    for (f, a), p in pairs.items():
        if a == "A1":
            continue
        r = stale_rate(p, level_upper=SECONDARY_LEVEL, draws=draws)
        r["recomputes_from_supplied_inputs"] = bool(r["upper"] < RECOMPUTE_THRESHOLD)
        res["secondary"][f"{f}/{a}"] = r
    # accuracy drop, Holm over the six permutation p
    gaps = {f"{f}/{a}": safe_gap(p, draws=draws) for (f, a), p in pairs.items()}
    if gaps:
        adj = holm([g["perm_p"] for g in gaps.values()], family_size=6)
        for g, pa in zip(gaps.values(), adj):
            g["perm_p_holm"] = round(float(pa), 4)
    res["accuracy_drop_original_minus_edited"] = gaps
    # exploratory
    ex = {}
    for (f, a), p in pairs.items():
        key = f"{f}/{a}"
        if a == "A1":
            ex[f"{key}/control_outside_window"] = stale_rate(p[~p.in_window_120], draws=draws)
        for ot, sub in p.groupby(p.output_type.where(p.output_type == "decimal", "integer_or_date")):
            ex[f"{key}/output_{ot}"] = stale_rate(sub[sub.in_window_120] if a == "A1" else sub, draws=draws)
        base = p[p.in_window_120] if a == "A1" else p
        for col, lab in (("S1", "S1_no_alt_unit"), ("S2", "S2_no_alt_unit_or_bmi"), ("S3", "S3_no_implausible")):
            drop = set(sens.loc[sens[col], "id"])
            ex[f"{key}/{lab}"] = stale_rate(base[~base.id.isin(drop)], draws=draws)
    res["exploratory"] = ex
    counts = edits.calculator_name.value_counts()
    keep = set(counts[counts >= PER_CALC_FLOOR].index)
    per = []
    for (f, a), p in pairs.items():
        base = p[p.in_window_120] if a == "A1" else p
        base = base.assign(calc_group=base.calculator.where(base.calculator.isin(keep), "other (< 10 edits)"))
        for c, sub in base.groupby("calc_group"):
            r = stale_rate(sub, draws=min(draws, 2000)); per.append(dict(family=f, arm=a, calculator=c, **r))
    res["per_calculator"] = per
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE.parent / "output" / "experiments"))
    ap.add_argument("--out", default=str(HERE.parent / "output" / "experiments" / "counterfactual_v130"))
    ap.add_argument("--same-family", action="store_true", help="Amendment 3 read-out only: writes readout_qwen2.json")
    a = ap.parse_args(argv)
    if a.same_family:
        res = same_family_readout(Path(a.root)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        (out / "readout_qwen2.json").write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps({k: res[k] for k in ("coverage", "control_outside_window", "same_family")}, indent=1, default=str))
        return
    res = readout(Path(a.root)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    per = pd.DataFrame(res.pop("per_calculator")); per.to_csv(out / "per_calculator_stale.csv", index=False)
    (out / "readout.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("coverage", "primary") if k in res}, indent=1, default=str))


if __name__ == "__main__":
    main()
