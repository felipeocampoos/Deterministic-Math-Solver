"""Read-out for the wrong-formula and name-obfuscated placebo arms (#42), as task/PLACEBO_PREREGISTRATION.md fixes it.

  python analysis/placebo_analysis.py [--placebo-root DIR] [--baseline-root DIR ...] [--out-dir DIR]

Run from gpt_and_med_lm_evaluation/. Zero model calls. Arms per model (Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3):
`correct`, `sibling_wrong`, `unrelated_fluent`, `name_obfuscated`, `shuffled_tokens` (exploratory) from
output/experiments/medcalc_placebo/<mode>/, and `no_formula` = the ladder's A3b (same open-book template, formula
suppressed, 250-word note, gold entities), read from the main checkout.

Writes, under --out-dir (default output/experiments/medcalc_placebo/):
  placebo_arms.csv      accuracy, rows, blank rate and numeric-parse rate per arm and model (the gates)
  placebo_recovery.csv  R = (arm - no_formula) / (correct - no_formula), calculator-cluster bootstrap, verdict
  placebo_contrasts.csv the eight contrasts per model: each placebo arm against `correct` and `no_formula`;
                        calculator-cluster interval, case-level interval (anticonservative), sign-flip p over
                        calculators, Holm within model
  placebo_tost.csv      TOST at 6 pp on correct - sibling_wrong with the realised MDE and the stated verdict
  placebo_trend.csv     linear trend across {no_formula, shuffled_tokens, correct} (exploratory)
  placebo_highgain.csv  the 15 calculators with the largest correct - no_formula delta; selected on seeds 42-43,
                        contrasts evaluated on seeds 44-46 only
  placebo_mapping.csv   sibling_wrong under mapping seeds 0, 1, 2 on the 20-calculator subset (when --mapping-root exists)
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multiplicity import holm  # noqa: E402
from paper_paired_stats import as_frame, paired_gap  # noqa: E402

MODELS = {"qwen": "Qwen_Qwen2.5-7B-Instruct", "mistral": "mistralai_Mistral-7B-Instruct-v0.3"}
LADDER = {"qwen": "medcalc_bench_decomp_ladder_qwen", "mistral": "medcalc_bench_decomp_ladder_mistral"}
PLACEBOS = ["sibling_wrong", "unrelated_fluent", "name_obfuscated", "shuffled_tokens"]
MODES = ["correct"] + PLACEBOS
SEEDS = [42, 43, 44, 45, 46]
DRAWS = 10000
MARGIN = 6.0
COLS = ["id", "seed", "is_correct", "calculator_name", "raw_prediction", "entity_mode", "suppress_formula",
        "formula_mode", "formula_present"]


def _read(files: list[str], expected_files: int, label: str) -> pd.DataFrame:
    files = sorted(f for f in files if "backup" not in f and "quarantine" not in f)
    if len(files) != expected_files:
        raise FileNotFoundError(f"{label}: expected {expected_files} results files, found {len(files)}")
    df = pd.concat(pd.read_csv(f, usecols=lambda c: c in COLS) for f in files)
    df = df.drop_duplicates(["seed", "id"], keep="last")
    df["is_correct"] = df["is_correct"].astype(str) == "True"
    if sorted(df.seed.unique()) != SEEDS or (df.groupby("seed").id.nunique() != 1100).any():
        raise ValueError(f"{label}: need seeds {SEEDS}, 1,100 unique ids each")
    return df


def load_placebo(root: Path, mode: str, model: str) -> pd.DataFrame:
    df = _read(glob.glob(f"{root}/{mode}/test/*/free_text/medcalc_open_book/{MODELS[model]}/all/results_*.csv"), 5,
               f"{model}/{mode}")
    if set(df.formula_mode.astype(str)) != {mode}:
        raise ValueError(f"{model}/{mode}: formula_mode column is {sorted(set(df.formula_mode.astype(str)))}")
    if set(df.entity_mode.astype(str)) != {"gold"}:
        raise ValueError(f"{model}/{mode}: entity_mode is not gold")
    return df


def load_no_formula(base: Path, model: str) -> pd.DataFrame:
    df = _read(glob.glob(f"{base}/{LADDER[model]}/A3b/test/*/*/*/*/all/results_*.csv"), 5, f"{model}/no_formula(A3b)")
    if set(df.entity_mode.astype(str)) != {"gold"} or not df.suppress_formula.astype(str).eq("True").all():
        raise ValueError(f"{model}/A3b: expected gold entities with the formula suppressed")
    return df


def blank_and_parse(df: pd.DataFrame) -> tuple[float, float]:
    p = df["raw_prediction"]
    blank = p.isna() | (p.astype(str).str.strip() == "")
    num = pd.to_numeric(p.astype(str).str.extract(r"(-?\d+(?:\.\d+)?)")[0], errors="coerce")
    return float(blank.mean()), float(num.notna().mean())


def calc_means(df: pd.DataFrame) -> pd.Series:
    """Per-calculator accuracy (percent), seeds and cases pooled; each calculator carries its 20 cases together."""
    return df.groupby("calculator_name").is_correct.mean() * 100


def ratio_boot(c: np.ndarray, a: np.ndarray, n: np.ndarray, rng) -> tuple[float, tuple, tuple]:
    """R = (arm - no_formula)/(correct - no_formula) on the calculator means; cluster bootstrap over calculators
    (all 20 cases of a calculator move together). Returns R, CI of R and the CI of correct - no_formula."""
    k = len(c)
    idx = rng.integers(0, k, size=(DRAWS, k))
    mc, ma, mn = c[idx].mean(1), a[idx].mean(1), n[idx].mean(1)
    den = mc - mn
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (ma - mn) / den
    r = r[np.isfinite(r)]
    point = (a.mean() - n.mean()) / (c.mean() - n.mean())
    den_ci = tuple(np.percentile(den, [2.5, 97.5]))
    return float(point), tuple(np.percentile(r, [2.5, 97.5])), den_ci


def verdict(r: float, lo: float, hi: float) -> str:
    if hi < 0.5 and r <= 0.25:
        return "collapses"
    if lo > 0.5 and r >= 0.75:
        return "retained"
    return "intermediate or unresolved"


def signflip_p(d: np.ndarray, rng) -> float:
    """Sign-flip permutation over calculators (the unit the manipulation is assigned to)."""
    obs = abs(d.mean())
    signs = rng.choice([-1, 1], size=(DRAWS, len(d)))
    return float((np.sum(np.abs((d * signs).mean(1)) >= obs) + 1) / (DRAWS + 1))


def ranked(delta: pd.Series) -> list:
    """Calculators ordered by delta descending, ties broken by name ascending. `Series.sort_values` is not stable and
    the deltas are multiples of 2.5 pp, so ties are common; an unkeyed sort made the subgroup depend on the pandas
    version. The delta is rounded to 6 decimals so that float noise cannot split a tie."""
    return [k for k, _ in sorted(delta.items(), key=lambda kv: (-round(float(kv[1]), 6), str(kv[0])))]


def per_calc_diff(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    return (calc_means(a) - calc_means(b).reindex(calc_means(a).index)).to_numpy()


def fmt(ci) -> str:
    return "[%.2f, %.2f]" % tuple(ci)


def analyse(model: str, arms: dict[str, pd.DataFrame]) -> dict[str, list[dict]]:
    out = {k: [] for k in ("arms", "recovery", "contrasts", "tost", "trend", "highgain")}
    nf, cor = arms["no_formula"], arms["correct"]
    for name, df in arms.items():
        b, p = blank_and_parse(df)
        out["arms"].append(dict(model=model, arm=name, n_rows=len(df), n_seeds=df.seed.nunique(),
                                acc_pp=100 * df.is_correct.mean(), blank_rate=b, numeric_parse_rate=p))
    rng = np.random.default_rng(0)
    cm, nm = calc_means(cor), calc_means(nf).reindex(calc_means(cor).index)
    dco = ratio_boot(cm.to_numpy(), cm.to_numpy(), nm.to_numpy(), np.random.default_rng(0))[2]
    gain_resolved = not (dco[0] <= 0 <= dco[1])
    for mode in PLACEBOS:
        am = calc_means(arms[mode]).reindex(cm.index)
        if gain_resolved:
            r, rci, _ = ratio_boot(cm.to_numpy(), am.to_numpy(), nm.to_numpy(), np.random.default_rng(0))
            v = verdict(r, *rci)
        else:
            r, rci, v = float("nan"), (float("nan"),) * 2, "not reported (correct - no_formula includes 0)"
        out["recovery"].append(dict(model=model, arm=mode, exploratory=mode == "shuffled_tokens", R=r,
                                    R_ci95=fmt(rci), correct_minus_no_formula_ci95=fmt(dco), verdict=v))
    rows = []
    for mode in PLACEBOS:
        for refname in ("correct", "no_formula"):
            g = paired_gap(as_frame(arms[mode]), as_frame(arms[refname]), draws=DRAWS, seed=0)
            p = signflip_p(per_calc_diff(arms[mode], arms[refname]), np.random.default_rng(1))
            rows.append(dict(model=model, contrast=f"{mode} - {refname}", exploratory=mode == "shuffled_tokens",
                             arm_acc_pp=g["solver_acc"], ref_acc_pp=g["ref_acc"], diff_pp=g["diff_pp"],
                             cluster95_pp=g["cluster95"], case95_pp_anticonservative=g["case95"],
                             signflip_p_calculators=p, mde80_cluster_pp=g["mde80_cluster"]))
    adj = holm([r["signflip_p_calculators"] for r in rows])
    for r, a in zip(rows, adj):
        r["holm_p"] = float(a)
    out["contrasts"] = rows
    g = paired_gap(as_frame(cor), as_frame(arms["sibling_wrong"]), draws=DRAWS, seed=0)
    lo90, hi90 = (float(x) for x in g["cluster90"].strip("[]").split(","))
    mde = g["mde80_cluster"]
    equiv = lo90 > -MARGIN and hi90 < MARGIN
    if abs(lo90) > MARGIN and abs(hi90) > MARGIN and lo90 * hi90 > 0:
        # the whole 90% interval lies beyond the margin: non-equivalence is established whatever the MDE
        stated = f"not equivalent: the whole 90% interval lies beyond {MARGIN:g} pp"
    elif mde <= MARGIN:
        stated = "equivalent within 6 pp" if equiv else "not equivalent within 6 pp"
    else:
        stated = f"unresolved at the 6 pp margin (realised MDE {mde} pp > 6)"
    out["tost"].append(dict(model=model, contrast="correct - sibling_wrong", diff_pp=g["diff_pp"],
                            cluster90_pp=g["cluster90"], margin_pp=MARGIN, inside_margin=equiv,
                            mde80_cluster_pp=mde, verdict_stated=stated))
    # trend across {no_formula, shuffled_tokens, correct}: slope on scores 0,1,2 over calculator means, permutation of
    # the three arm values within each calculator
    sm = calc_means(arms["shuffled_tokens"]).reindex(cm.index)
    M = np.vstack([nm.to_numpy(), sm.to_numpy(), cm.to_numpy()]).T          # k x 3, ordered by the score
    slope = lambda X: ((X * np.array([-1.0, 0.0, 1.0])).sum(1)).mean() / 2
    rng_t = np.random.default_rng(2)
    perm = np.array([slope(np.take_along_axis(M, np.argsort(rng_t.random(M.shape), axis=1), axis=1))
                     for _ in range(DRAWS)])
    obs = slope(M)
    out["trend"].append(dict(model=model, slope_pp_per_step=obs, perm_p=float((np.sum(np.abs(perm) >= abs(obs)) + 1)
                                                                              / (DRAWS + 1)), exploratory=True,
                             note="shuffled_tokens sits between no_formula and correct only if the slope is linear"))
    # high-gain subgroup: delta from seeds 42-43 picks the 15; contrasts on seeds 44-46
    sel = cor[cor.seed.isin([42, 43])]; sel_n = nf[nf.seed.isin([42, 43])]
    delta = calc_means(sel) - calc_means(sel_n).reindex(calc_means(sel).index)
    top = ranked(delta)[:15]
    full = pd.Series(ranked(cm - nm))
    ev = {k: v[v.seed.isin([44, 45, 46]) & v.calculator_name.isin(top)] for k, v in arms.items()}
    cme, nme = calc_means(ev["correct"]), calc_means(ev["no_formula"]).reindex(calc_means(ev["correct"]).index)
    for mode in PLACEBOS:
        ame = calc_means(ev[mode]).reindex(cme.index)
        r, rci, den = ratio_boot(cme.to_numpy(), ame.to_numpy(), nme.to_numpy(), np.random.default_rng(0))
        out["highgain"].append(dict(model=model, arm=mode, n_calc=len(top), seeds="44-46",
                                    correct_acc=cme.mean(), no_formula_acc=nme.mean(), arm_acc=ame.mean(),
                                    R=r, R_ci95=fmt(rci), overlap_with_full_sample_top15=len(set(top) & set(full[:15])),
                                    selected=";".join(top)))
    return out


def mapping_sensitivity(model: str, placebo_root: Path, mapping_root: Path, base: Path) -> list[dict]:
    """sibling_wrong under mapping seeds 0, 1, 2 on the pre-specified 20-calculator subset (400 cases).

    Seed 0 is the primary run restricted to the subset ids; seeds 1 and 2 come from medcalc_placebo_mapping/map<k>/.
    Per seed: accuracy, correct and no_formula on the same ids, R with the calculator-cluster bootstrap over the 20
    calculators, and the verdict. The preregistered rule: the verdict must hold for all three seeds, else
    the result is reported as mapping-dependent."""
    ids = set(pd.read_csv(placebo_root / "mapping_subset_ids.csv").id)
    cor = load_placebo(placebo_root, "correct", model)
    nf = load_no_formula(base, model)
    cor, nf = cor[cor.id.isin(ids)], nf[nf.id.isin(ids)]
    cm, nm = calc_means(cor), calc_means(nf).reindex(calc_means(cor).index)
    rows = []
    for k in (0, 1, 2):
        if k == 0:
            arm = load_placebo(placebo_root, "sibling_wrong", model)
        else:
            files = glob.glob(f"{mapping_root}/map{k}/test/*/free_text/medcalc_open_book/{MODELS[model]}/"
                              f"mapping_subset_ids_all/results_*.csv")
            files = sorted(f for f in files if "backup" not in f)
            if len(files) != 5:
                raise FileNotFoundError(f"{model}/map{k}: expected 5 results files, found {len(files)}")
            arm = pd.concat(pd.read_csv(f, usecols=lambda c: c in COLS) for f in files).drop_duplicates(["seed", "id"], keep="last")
            arm["is_correct"] = arm["is_correct"].astype(str) == "True"
            if set(arm.formula_mode.astype(str)) != {"sibling_wrong"}:
                raise ValueError(f"{model}/map{k}: formula_mode is not sibling_wrong")
            if arm.groupby("seed").id.nunique().min() != 400 or not set(arm.id) <= ids:
                raise ValueError(f"{model}/map{k}: need 400 ids per seed, all from the subset")
        arm = arm[arm.id.isin(ids)]
        am = calc_means(arm).reindex(cm.index)
        r, rci, den = ratio_boot(cm.to_numpy(), am.to_numpy(), nm.to_numpy(), np.random.default_rng(0))
        gain = not (den[0] <= 0 <= den[1])
        rows.append(dict(model=model, mapping_seed=k, n_calc=len(cm), n_cases=int(arm.id.nunique()),
                         sibling_acc_pp=100 * arm.is_correct.mean(), correct_acc_pp=100 * cor.is_correct.mean(),
                         no_formula_acc_pp=100 * nf.is_correct.mean(), R=r, R_ci95=fmt(rci),
                         correct_minus_no_formula_ci95=fmt(den),
                         verdict=verdict(r, *rci) if gain else "not reported (correct - no_formula includes 0)"))
    held = len({r["verdict"] for r in rows}) == 1
    for r in rows:
        r["verdict_holds_for_all_three_seeds"] = held
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--placebo-root", type=Path, default=Path("output/experiments/medcalc_placebo"))
    ap.add_argument("--baseline-root", type=Path, default=Path("output/experiments"),
                    help="directory holding the ladder runs (A3b is the no_formula arm)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--mapping-root", type=Path, default=Path("output/experiments/medcalc_placebo_mapping"),
                    help="mapping-seed 1 and 2 runs of sibling_wrong on the 20-calculator subset (skipped if absent)")
    a = ap.parse_args(argv)
    out_dir = a.out_dir or a.placebo_root
    res = {k: [] for k in ("arms", "recovery", "contrasts", "tost", "trend", "highgain")}
    for model in MODELS:
        arms = {m: load_placebo(a.placebo_root, m, model) for m in MODES}
        arms["no_formula"] = load_no_formula(a.baseline_root, model)
        ids = [set(v.id) for v in arms.values()]
        if any(i != ids[0] for i in ids):
            raise ValueError(f"{model}: arms do not cover the same ids")
        for k, v in analyse(model, arms).items():
            res[k].extend(v)
    if a.mapping_root.exists():
        res["mapping"] = []
        for model in MODELS:
            res["mapping"].extend(mapping_sensitivity(model, a.placebo_root, a.mapping_root, a.baseline_root))
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    for k, rows in res.items():
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"placebo_{k}.csv", index=False, float_format="%.6g")
        print(f"\n== placebo_{k}.csv"); print(df.drop(columns=[c for c in ("selected",) if c in df]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
