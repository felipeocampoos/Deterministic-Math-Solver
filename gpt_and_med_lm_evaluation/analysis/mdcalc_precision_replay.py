"""Sensitivity of MedCalc-Bench Program-Solve (E4) vs Open-book arithmetic (A3) gaps
to decimal tolerance vs output-precision format, measured without model calls.

MedCalc-Bench Verified scores `output_type == "decimal"` cases against a +/-5%
interval `[lower_limit, upper_limit]`, whereas `integer` and `date` cases are
exact matches. This script keeps `integer`, `date`, and any other non-decimal
rows identical to `run_medcalc_bench_free_text.score_prediction` and rescores
`decimal` rows under four rules:

  1. published_5pct: committed benchmark interval `[lower_limit, upper_limit]`.
  2. displayed_half_ulp: |parsed - gt| <= 0.5 * 10^(-d), where d is the number
     of decimal places written in `ground_truth_answer`.
  3. displayed_round_half_up: `parsed` and `gt` match after rounding to d
     decimal places with `ROUND_HALF_UP`.
  4. own_precision: `parsed` and `gt` match after rounding with `ROUND_HALF_UP`
     to `min(d_pred, d_gt)` decimal places, where `d_pred` is the number of
     decimal places written in `parsed_prediction` (a precision-matched format
     control; lenient on coarse integer-rounded answers, so it is a diagnostic
     bound rather than a replacement scorer).

Note on `ground_truth_answer` string formatting: trailing fractional zeros in
stored strings (e.g. `'131.0'`) preserve `d = 1`, whereas a gold value stored
without trailing zeros (e.g. `'131'`) yields `d = 0` and widens `displayed_half_ulp`
and `displayed_round_half_up`. In MedCalc-Bench Verified, 352 of the 680 decimal
cases store 5 decimal places and 171 store 1, so `displayed_half_ulp` mostly
penalises prose answers in A3 that report fewer decimal places than the stored
gold string rather than measuring pure arithmetic error.

Committed per-case CSVs are never modified. Paired gaps and 10,000-draw seeded
calculator-cluster bootstrap 95% CIs (55 clusters) reuse
`paper_paired_stats.paired_gap` and `paper_paired_stats.cluster_stats`.

Outputs under output/experiments/mdcalc_precision_replay/:
  precision_gaps.csv
  per_calculator_deltas.csv
  RESULTS.md

Usage, from gpt_and_med_lm_evaluation/ or repo root:
  python gpt_and_med_lm_evaluation/analysis/mdcalc_precision_replay.py [out_dir]
"""
from __future__ import annotations

import argparse
import sys
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

EVAL_DIR = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = Path(__file__).resolve().parent
for _path in (str(EVAL_DIR), str(ANALYSIS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from family_roots import arm_root  # noqa: E402
from formulate_failure_buckets import assert_arm_config  # noqa: E402
from paper_paired_stats import as_frame, cluster_stats, paired_gap, result_files  # noqa: E402
from run_medcalc_bench_free_text import (  # noqa: E402
    decimal_from_string,
    extract_answer_numeric,
    normalize_text,
    score_prediction,
)

DEFAULT_EXP_ROOT = EVAL_DIR / "output" / "experiments"
DEFAULT_OUT = DEFAULT_EXP_ROOT / "mdcalc_precision_replay"

RULES = ("published_5pct", "displayed_half_ulp", "displayed_round_half_up", "own_precision")

# (family, checkpoint_label, comparator_label, e4_tree_name, a3_tree_name)
CHECKPOINTS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("qwen", "Qwen2.5-7B", "E4 vs A3", Path(arm_root("qwen", "E4")).name, Path(arm_root("qwen", "A3")).name),
    ("qwen32b", "Qwen2.5-32B-AWQ", "E4 vs A3", Path(arm_root("qwen32b", "E4")).name, Path(arm_root("qwen32b", "A3")).name),
    ("qwencoder", "Qwen2.5-Coder-7B", "E4 vs A3", Path(arm_root("qwencoder", "E4")).name, Path(arm_root("qwencoder", "A3")).name),
    ("qwen72b", "Qwen2.5-72B-AWQ", "E4 vs A3", Path(arm_root("qwen72b", "E4")).name, Path(arm_root("qwen72b", "A3")).name),
    ("mistral", "Mistral-7B-v0.3", "E4 vs A3", Path(arm_root("mistral", "E4")).name, Path(arm_root("mistral", "A3")).name),
    ("phi35", "Phi-3.5-mini", "E4 vs A3", Path(arm_root("phi35", "E4")).name, Path(arm_root("phi35", "A3")).name),
    ("llama", "Llama-3.1-8B", "E4 vs A3", Path(arm_root("llama", "E4")).name, Path(arm_root("llama", "A3")).name),
    ("medgemma4b", "MedGemma-4B-it", "E4 vs A3", Path(arm_root("medgemma4b", "E4")).name, Path(arm_root("medgemma4b", "A3")).name),
    ("medgemma27b", "MedGemma-27B-text-it", "E4 vs A3", Path(arm_root("medgemma27b", "E4")).name, Path(arm_root("medgemma27b", "A3")).name),
    ("gptoss", "gpt-oss-120b", "E4@8192 vs A3full", Path(arm_root("gptoss", "E4")).name, Path(arm_root("gptoss", "A3")).name),
    (
        "gptoss_samestack",
        "gpt-oss-120b (same-stack A3)",
        "E4@8192 vs A3full_rule",
        Path(arm_root("gptoss", "E4")).name,
        "medcalc_bench_decomp_ladder_gptoss_a3_fullnote_rule",
    ),
)

KEY_SUMMARY_FAMILIES = ("qwen", "qwen32b", "qwencoder", "phi35", "mistral", "gptoss")

NEEDED_COLS = {
    "id",
    "seed",
    "calculator_name",
    "output_type",
    "ground_truth_answer",
    "lower_limit",
    "upper_limit",
    "raw_prediction",
    "parsed_prediction",
    "is_correct",
    "run_id",
    "entity_mode",
    "program_open_book",
    "open_book",
    "formula_present",
    "suppress_formula",
}

PRECISION_GAP_COLS = [
    "family",
    "checkpoint",
    "comparator",
    "rule",
    "n_cases",
    "n_seeds",
    "n_calc",
    "n_case_seed",
    "a3_acc",
    "e4_acc",
    "diff_pp",
    "a3_shift_vs_5pct_pp",
    "e4_shift_vs_5pct_pp",
    "diff_shift_vs_5pct_pp",
    "decimal_n_cases",
    "decimal_a3_acc",
    "decimal_e4_acc",
    "decimal_diff_pp",
    "a3_5pct_to_ulp_flips",
    "a3_flips_fewer_decimals",
    "a3_flips_fewer_decimals_pct",
    "e4_5pct_to_ulp_flips",
    "e4_flips_fewer_decimals",
    "e4_flips_fewer_decimals_pct",
    "wins",
    "losses",
    "mcnemar_p",
    "perm_p",
    "cluster_perm_p",
    "case95",
    "cluster95",
    "se_cluster",
]

PER_CALC_COLS = [
    "family",
    "checkpoint",
    "comparator",
    "calculator_name",
    "output_type",
    "n_cases",
    "n_case_seed",
    "a3_5pct",
    "e4_5pct",
    "diff_5pct_pp",
    "a3_half_ulp",
    "e4_half_ulp",
    "diff_half_ulp_pp",
    "a3_round_half_up",
    "e4_round_half_up",
    "diff_round_half_up_pp",
    "a3_own_precision",
    "e4_own_precision",
    "diff_own_precision_pp",
    "a3_shift_half_ulp_pp",
    "e4_shift_half_ulp_pp",
    "diff_shift_half_ulp_pp",
    "a3_shift_round_half_up_pp",
    "e4_shift_round_half_up_pp",
    "diff_shift_round_half_up_pp",
    "a3_shift_own_precision_pp",
    "e4_shift_own_precision_pp",
    "diff_shift_own_precision_pp",
]


def decimal_places_of(value: Decimal) -> int:
    """Return number of decimal places encoded in a finite Decimal (0 for integers)."""
    if not value.is_finite():
        raise ValueError(f"Non-finite Decimal: {value!r}")
    exp = value.as_tuple().exponent
    if not isinstance(exp, int):
        raise ValueError(f"Unexpected non-integer Decimal exponent for {value!r}")
    return max(0, -exp)


def infer_decimal_places(ground_truth_answer: str) -> int:
    """Infer displayed decimal places d from a ground-truth numeric string.

    Preserves trailing fractional zeros (e.g. '90.50' -> 2, '131.0' -> 1, '42' -> 0)
    and handles scientific notation (e.g. '1.23e-4' -> 6, '1.2e3' -> 0). Note that
    if a gold string strips trailing zeros ('131' instead of '131.0'), d decreases
    and the resulting half-ULP / round-half-up band is correspondingly wider.
    """
    value = decimal_from_string(ground_truth_answer)
    if value is None or not value.is_finite():
        raise ValueError(f"Non-finite or unparseable decimal ground truth: {ground_truth_answer!r}")
    return decimal_places_of(value)


def score_decimal_value(
    parsed: Optional[Decimal],
    ground_truth_answer: str,
    lower_limit: str,
    upper_limit: str,
    rule: str,
) -> bool:
    """Score a parsed Decimal prediction for an output_type == 'decimal' case."""
    if parsed is None or not parsed.is_finite():
        return False
    if rule == "published_5pct":
        lo = decimal_from_string(lower_limit)
        hi = decimal_from_string(upper_limit)
        return (
            lo is not None
            and hi is not None
            and lo.is_finite()
            and hi.is_finite()
            and (lo <= parsed <= hi)
        )

    gt = decimal_from_string(ground_truth_answer)
    if gt is None or not gt.is_finite():
        return False
    d = infer_decimal_places(ground_truth_answer)

    if rule == "own_precision":
        d_eff = min(decimal_places_of(parsed), d)
        unit_eff = Decimal(10) ** (-d_eff)
        try:
            return parsed.quantize(unit_eff, rounding=ROUND_HALF_UP) == gt.quantize(unit_eff, rounding=ROUND_HALF_UP)
        except (InvalidOperation, ArithmeticError):
            return False

    unit = Decimal(10) ** (-d)

    if rule == "displayed_half_ulp":
        tol = Decimal("0.5") * unit
        return abs(parsed - gt) <= tol

    if rule == "displayed_round_half_up":
        try:
            return parsed.quantize(unit, rounding=ROUND_HALF_UP) == gt.quantize(unit, rounding=ROUND_HALF_UP)
        except (InvalidOperation, ArithmeticError):
            return False

    raise ValueError(f"Unknown tolerance rule: {rule!r}")


def score_row(
    *,
    raw_prediction: str,
    parsed_prediction: Optional[str],
    output_type: str,
    ground_truth_answer: str,
    lower_limit: str,
    upper_limit: str,
    rule: str,
    reextract: bool = False,
) -> bool:
    """Score a single case row under the given tolerance rule."""
    if normalize_text(output_type) != "decimal":
        return bool(
            score_prediction(
                raw_prediction=raw_prediction,
                output_type=output_type,
                ground_truth_answer=ground_truth_answer,
                lower_limit=lower_limit,
                upper_limit=upper_limit,
            ).is_correct
        )

    if reextract or parsed_prediction is None:
        parsed = extract_answer_numeric(str(raw_prediction))
    else:
        parsed = decimal_from_string(str(parsed_prediction))
    return score_decimal_value(parsed, ground_truth_answer, lower_limit, upper_limit, rule)


def rescore_dataframe(
    df: pd.DataFrame,
    rules: Iterable[str] = RULES,
    *,
    reextract: bool = False,
) -> Dict[str, pd.Series]:
    """Return boolean correctness Series for each requested rule on a results DataFrame."""
    rule_list = tuple(rules)
    has_parsed_col = "parsed_prediction" in df.columns
    non_decimal_cache: Dict[Tuple[str, str, str, str, str], bool] = {}
    gt_cache: Dict[str, Tuple[Optional[Decimal], int, Decimal, Decimal, Optional[Decimal]]] = {}

    outputs: Dict[str, List[bool]] = {rule: [] for rule in rule_list}
    raw_col = df["raw_prediction"].astype(str).tolist()
    otype_col = df["output_type"].astype(str).tolist()
    gt_col = df["ground_truth_answer"].astype(str).tolist()
    lo_col = df["lower_limit"].astype(str).tolist()
    hi_col = df["upper_limit"].astype(str).tolist()
    pp_col = df["parsed_prediction"].astype(str).tolist() if has_parsed_col else [None] * len(df)

    for raw, otype, gt_str, lo_str, hi_str, pp_str in zip(
        raw_col, otype_col, gt_col, lo_col, hi_col, pp_col
    ):
        norm_type = normalize_text(otype)
        if norm_type != "decimal":
            key = (otype, raw, gt_str, lo_str, hi_str)
            ok = non_decimal_cache.get(key)
            if ok is None:
                ok = bool(
                    score_prediction(
                        raw_prediction=raw,
                        output_type=otype,
                        ground_truth_answer=gt_str,
                        lower_limit=lo_str,
                        upper_limit=hi_str,
                    ).is_correct
                )
                non_decimal_cache[key] = ok
            for rule in rule_list:
                outputs[rule].append(ok)
            continue

        if reextract or pp_str is None:
            parsed = extract_answer_numeric(raw)
        else:
            parsed = decimal_from_string(pp_str)

        if parsed is None or not parsed.is_finite():
            for rule in rule_list:
                outputs[rule].append(False)
            continue

        cached_gt = gt_cache.get(gt_str)
        if cached_gt is None:
            gt_dec = decimal_from_string(gt_str)
            if gt_dec is not None and gt_dec.is_finite():
                d = infer_decimal_places(gt_str)
                unit = Decimal(10) ** (-d)
                tol = Decimal("0.5") * unit
                gt_q = gt_dec.quantize(unit, rounding=ROUND_HALF_UP)
                cached_gt = (gt_dec, d, unit, tol, gt_q)
            else:
                cached_gt = (None, 0, Decimal(1), Decimal("0.5"), None)
            gt_cache[gt_str] = cached_gt
        gt_dec, d_gt, unit, tol, gt_q = cached_gt
        d_pred = decimal_places_of(parsed)

        for rule in rule_list:
            if rule == "published_5pct":
                lo = decimal_from_string(lo_str)
                hi = decimal_from_string(hi_str)
                ok = (
                    lo is not None
                    and hi is not None
                    and lo.is_finite()
                    and hi.is_finite()
                    and (lo <= parsed <= hi)
                )
            elif gt_dec is None or gt_q is None:
                ok = False
            elif rule == "displayed_half_ulp":
                ok = abs(parsed - gt_dec) <= tol
            elif rule == "displayed_round_half_up":
                try:
                    ok = parsed.quantize(unit, rounding=ROUND_HALF_UP) == gt_q
                except (InvalidOperation, ArithmeticError):
                    ok = False
            elif rule == "own_precision":
                d_eff = min(d_pred, d_gt)
                unit_eff = Decimal(10) ** (-d_eff)
                try:
                    ok = parsed.quantize(unit_eff, rounding=ROUND_HALF_UP) == gt_dec.quantize(
                        unit_eff, rounding=ROUND_HALF_UP
                    )
                except (InvalidOperation, ArithmeticError):
                    ok = False
            else:
                raise ValueError(f"Unknown tolerance rule: {rule!r}")
            outputs[rule].append(ok)

    return {rule: pd.Series(vals, index=df.index, dtype=bool) for rule, vals in outputs.items()}


def count_fewer_decimal_flips(
    df: pd.DataFrame,
    scores_5pct: pd.Series,
    scores_half_ulp: pd.Series,
) -> Tuple[int, int, float]:
    """Among decimal rows passing published_5pct and failing displayed_half_ulp,
    return (n_flips, n_fewer_decimals, pct_fewer_decimals).
    """
    dec_mask = df["output_type"].map(normalize_text) == "decimal"
    flip_mask = dec_mask & scores_5pct & (~scores_half_ulp)
    n_flips = int(flip_mask.sum())
    if n_flips == 0:
        return 0, 0, 0.0

    fewer = 0
    sub = df.loc[flip_mask, ["parsed_prediction", "ground_truth_answer"]]
    for pp_str, gt_str in sub.itertuples(index=False):
        parsed = decimal_from_string(str(pp_str))
        d_gt = infer_decimal_places(str(gt_str))
        d_pred = decimal_places_of(parsed) if (parsed is not None and parsed.is_finite()) else 0
        if d_pred < d_gt:
            fewer += 1
    return n_flips, fewer, round(100.0 * fewer / n_flips, 1)


def load_arm_rows(tree_dir: Path, arm: str, leaf: str = "all") -> pd.DataFrame:
    """Load and validate deduplicated per-case rows for an arm under tree_dir."""
    paths = result_files(str(tree_dir), arm, leaf)
    if not paths:
        raise FileNotFoundError(f"No results CSVs found for arm={arm!r}, leaf={leaf!r} under {tree_dir}")
    frames = [
        pd.read_csv(p, dtype=str, keep_default_na=False, usecols=lambda c: c in NEEDED_COLS)
        for p in paths
    ]
    df = pd.concat(frames, ignore_index=True)
    assert_arm_config(df, arm, source=str(tree_dir / arm))
    df = df.drop_duplicates(["seed", "id"], keep="last").reset_index(drop=True)
    return df


def _truthy_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "1.0", "yes"})


def analyse_replay(
    exp_root: Path = DEFAULT_EXP_ROOT,
    *,
    families: Optional[Iterable[str]] = None,
    draws: int = 10000,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run tolerance replay across checkpoints.

    Returns (precision_gaps_df, per_calculator_deltas_df, crosscheck_df).
    """
    selected = set(families) if families is not None else None
    gap_rows: List[dict] = []
    calc_rows: List[dict] = []
    crosscheck_rows: List[dict] = []

    for family, checkpoint, comparator, e4_tree, a3_tree in CHECKPOINTS:
        if selected is not None and family not in selected:
            continue
        e4_df = load_arm_rows(exp_root / e4_tree, "E4", "all")
        a3_df = load_arm_rows(exp_root / a3_tree, "A3", "all")

        e4_scores = rescore_dataframe(e4_df, RULES, reextract=False)
        a3_scores = rescore_dataframe(a3_df, RULES, reextract=False)

        # Cross-check committed is_correct vs published_5pct and vs re-extracted raw_prediction
        e4_re = rescore_dataframe(e4_df, RULES, reextract=True)
        a3_re = rescore_dataframe(a3_df, RULES, reextract=True)
        for arm_label, arm_df, base_scores, re_scores in (
            ("E4", e4_df, e4_scores, e4_re),
            ("A3", a3_df, a3_scores, a3_re),
        ):
            comm_ok = _truthy_series(arm_df["is_correct"])
            n_comm_diff = int((comm_ok != base_scores["published_5pct"]).sum())
            crosscheck_rows.append(
                {
                    "family": family,
                    "arm": arm_label,
                    "n_rows": len(arm_df),
                    "published_5pct_vs_committed_diff": n_comm_diff,
                    "reextract_5pct_diff": int((base_scores["published_5pct"] != re_scores["published_5pct"]).sum()),
                    "reextract_half_ulp_diff": int(
                        (base_scores["displayed_half_ulp"] != re_scores["displayed_half_ulp"]).sum()
                    ),
                    "reextract_round_half_up_diff": int(
                        (base_scores["displayed_round_half_up"] != re_scores["displayed_round_half_up"]).sum()
                    ),
                    "reextract_own_precision_diff": int(
                        (base_scores["own_precision"] != re_scores["own_precision"]).sum()
                    ),
                }
            )

        a3_flips, a3_fewer, a3_fewer_pct = count_fewer_decimal_flips(
            a3_df, a3_scores["published_5pct"], a3_scores["displayed_half_ulp"]
        )
        e4_flips, e4_fewer, e4_fewer_pct = count_fewer_decimal_flips(
            e4_df, e4_scores["published_5pct"], e4_scores["displayed_half_ulp"]
        )

        base_stats: Optional[Tuple[float, float, float]] = None
        dec_mask_e4 = e4_df["output_type"].map(normalize_text) == "decimal"
        dec_mask_a3 = a3_df["output_type"].map(normalize_text) == "decimal"

        for rule in RULES:
            e4_frame = as_frame(e4_df.assign(is_correct=e4_scores[rule]))
            a3_frame = as_frame(a3_df.assign(is_correct=a3_scores[rule]))
            g = paired_gap(e4_frame, a3_frame, draws=draws, seed=seed)
            cs = cluster_stats(e4_frame, a3_frame, draws=draws, seed=seed)

            exact_e4 = float(e4_scores[rule].mean() * 100.0)
            exact_a3 = float(a3_scores[rule].mean() * 100.0)
            exact_diff = exact_e4 - exact_a3
            if base_stats is None:
                base_stats = (exact_a3, exact_e4, exact_diff)
            base_a3, base_e4, base_diff = base_stats

            dec_e4_acc = float(e4_scores[rule][dec_mask_e4].mean() * 100.0)
            dec_a3_acc = float(a3_scores[rule][dec_mask_a3].mean() * 100.0)
            dec_n_cases = int(e4_df.loc[dec_mask_e4, "id"].nunique())

            gap_rows.append(
                {
                    "family": family,
                    "checkpoint": checkpoint,
                    "comparator": comparator,
                    "rule": rule,
                    "n_cases": g["n_cases"],
                    "n_seeds": g["n_seeds"],
                    "n_calc": g["n_calc"],
                    "n_case_seed": g["n_case_seed"],
                    "a3_acc": g["ref_acc"],
                    "e4_acc": g["solver_acc"],
                    "diff_pp": g["diff_pp"],
                    "a3_shift_vs_5pct_pp": round(exact_a3 - base_a3, 2),
                    "e4_shift_vs_5pct_pp": round(exact_e4 - base_e4, 2),
                    "diff_shift_vs_5pct_pp": round(exact_diff - base_diff, 2),
                    "decimal_n_cases": dec_n_cases,
                    "decimal_a3_acc": round(dec_a3_acc, 2),
                    "decimal_e4_acc": round(dec_e4_acc, 2),
                    "decimal_diff_pp": round(dec_e4_acc - dec_a3_acc, 2),
                    "a3_5pct_to_ulp_flips": a3_flips,
                    "a3_flips_fewer_decimals": a3_fewer,
                    "a3_flips_fewer_decimals_pct": a3_fewer_pct,
                    "e4_5pct_to_ulp_flips": e4_flips,
                    "e4_flips_fewer_decimals": e4_fewer,
                    "e4_flips_fewer_decimals_pct": e4_fewer_pct,
                    "wins": g["wins"],
                    "losses": g["losses"],
                    "mcnemar_p": g["mcnemar_p"],
                    "perm_p": g["perm_p"],
                    "cluster_perm_p": cs["cluster_perm_p"],
                    "case95": g["case95"],
                    "cluster95": g["cluster95"],
                    "se_cluster": cs["se_cluster"],
                }
            )

        # Per-calculator paired breakdown across all 4 rules
        e4_calc = e4_df[["id", "seed", "calculator_name", "output_type"]].assign(
            e4_5pct=e4_scores["published_5pct"].values,
            e4_half_ulp=e4_scores["displayed_half_ulp"].values,
            e4_round_half_up=e4_scores["displayed_round_half_up"].values,
            e4_own_precision=e4_scores["own_precision"].values,
        )
        a3_calc = a3_df[["id", "seed"]].assign(
            a3_5pct=a3_scores["published_5pct"].values,
            a3_half_ulp=a3_scores["displayed_half_ulp"].values,
            a3_round_half_up=a3_scores["displayed_round_half_up"].values,
            a3_own_precision=a3_scores["own_precision"].values,
        )
        joined = e4_calc.merge(a3_calc, on=["id", "seed"], how="inner")
        for calc_name in sorted(joined["calculator_name"].unique()):
            sub = joined[joined["calculator_name"] == calc_name]
            otype = str(sub["output_type"].iloc[0])
            a3_5 = float(sub["a3_5pct"].mean() * 100.0)
            e4_5 = float(sub["e4_5pct"].mean() * 100.0)
            d_5 = e4_5 - a3_5

            a3_u = float(sub["a3_half_ulp"].mean() * 100.0)
            e4_u = float(sub["e4_half_ulp"].mean() * 100.0)
            d_u = e4_u - a3_u

            a3_r = float(sub["a3_round_half_up"].mean() * 100.0)
            e4_r = float(sub["e4_round_half_up"].mean() * 100.0)
            d_r = e4_r - a3_r

            a3_o = float(sub["a3_own_precision"].mean() * 100.0)
            e4_o = float(sub["e4_own_precision"].mean() * 100.0)
            d_o = e4_o - a3_o

            calc_rows.append(
                {
                    "family": family,
                    "checkpoint": checkpoint,
                    "comparator": comparator,
                    "calculator_name": calc_name,
                    "output_type": otype,
                    "n_cases": int(sub["id"].nunique()),
                    "n_case_seed": int(len(sub)),
                    "a3_5pct": round(a3_5, 2),
                    "e4_5pct": round(e4_5, 2),
                    "diff_5pct_pp": round(d_5, 2),
                    "a3_half_ulp": round(a3_u, 2),
                    "e4_half_ulp": round(e4_u, 2),
                    "diff_half_ulp_pp": round(d_u, 2),
                    "a3_round_half_up": round(a3_r, 2),
                    "e4_round_half_up": round(e4_r, 2),
                    "diff_round_half_up_pp": round(d_r, 2),
                    "a3_own_precision": round(a3_o, 2),
                    "e4_own_precision": round(e4_o, 2),
                    "diff_own_precision_pp": round(d_o, 2),
                    "a3_shift_half_ulp_pp": round(a3_u - a3_5, 2),
                    "e4_shift_half_ulp_pp": round(e4_u - e4_5, 2),
                    "diff_shift_half_ulp_pp": round(d_u - d_5, 2),
                    "a3_shift_round_half_up_pp": round(a3_r - a3_5, 2),
                    "e4_shift_round_half_up_pp": round(e4_r - e4_5, 2),
                    "diff_shift_round_half_up_pp": round(d_r - d_5, 2),
                    "a3_shift_own_precision_pp": round(a3_o - a3_5, 2),
                    "e4_shift_own_precision_pp": round(e4_o - e4_5, 2),
                    "diff_shift_own_precision_pp": round(d_o - d_5, 2),
                }
            )

    gaps_df = pd.DataFrame(gap_rows, columns=PRECISION_GAP_COLS)
    calcs_df = pd.DataFrame(calc_rows, columns=PER_CALC_COLS)
    xcheck_df = pd.DataFrame(crosscheck_rows)
    return gaps_df, calcs_df, xcheck_df


def _fmt_signed(val: float) -> str:
    return f"{val:+.2f}"


def write_results_md(
    out_dir: Path,
    gaps_df: pd.DataFrame,
    calcs_df: pd.DataFrame,
    xcheck_df: pd.DataFrame,
) -> None:
    """Write a deterministic Markdown summary separating format vs tolerance effects."""
    comm_mismatches = int(xcheck_df["published_5pct_vs_committed_diff"].sum()) if len(xcheck_df) else 0
    re_5 = int(xcheck_df["reextract_5pct_diff"].sum()) if len(xcheck_df) else 0
    re_u = int(xcheck_df["reextract_half_ulp_diff"].sum()) if len(xcheck_df) else 0
    re_r = int(xcheck_df["reextract_round_half_up_diff"].sum()) if len(xcheck_df) else 0
    re_o = int(xcheck_df["reextract_own_precision_diff"].sum()) if len(xcheck_df) else 0
    re_rows = xcheck_df[
        (xcheck_df["reextract_5pct_diff"] > 0)
        | (xcheck_df["reextract_half_ulp_diff"] > 0)
        | (xcheck_df["reextract_round_half_up_diff"] > 0)
        | (xcheck_df["reextract_own_precision_diff"] > 0)
    ]

    primary = gaps_df[gaps_df["family"] != "gptoss_samestack"]
    ulp = primary[primary["rule"] == "displayed_half_ulp"]
    rhu = primary[primary["rule"] == "displayed_round_half_up"]
    p5 = primary[primary["rule"] == "published_5pct"]

    lines: List[str] = [
        "# MDCalc-Bench Decimal Precision & Format Replay",
        "",
        "Zero-model-call rescore of committed MedCalc-Bench Verified per-case CSVs "
        "(1,100 cases x 5 seeds = 5,500 rows per arm; 55 calculators: 34 decimal / 680 cases, "
        "18 integer / 360 cases, 3 date / 60 cases). Integer and date scoring match "
        "`run_medcalc_bench_free_text.score_prediction` verbatim and are invariant across rules.",
        "",
        "## Headline takeaway: output-precision format dominates `displayed_half_ulp`",
        "",
    ]

    p5_by_fam = gaps_df[gaps_df["rule"] == "published_5pct"].set_index("family")
    ulp_by_fam = gaps_df[gaps_df["rule"] == "displayed_half_ulp"].set_index("family")
    own_by_fam = gaps_df[gaps_df["rule"] == "own_precision"].set_index("family")

    if len(ulp):
        min_a3_fewer = float(ulp["a3_flips_fewer_decimals_pct"].min())
        max_a3_fewer = float(ulp["a3_flips_fewer_decimals_pct"].max())
        min_e4_fewer = float(ulp["e4_flips_fewer_decimals_pct"].min())
        max_e4_fewer = float(ulp["e4_flips_fewer_decimals_pct"].max())
        ex_parts = []
        for fam_key, fam_lbl in (
            ("qwen", "Qwen2.5-7B"),
            ("qwen32b", "Qwen2.5-32B-AWQ"),
            ("gptoss", "gpt-oss-120b"),
        ):
            if fam_key in ulp_by_fam.index and fam_key in own_by_fam.index:
                u_dp = _fmt_signed(float(ulp_by_fam.loc[fam_key, "decimal_diff_pp"]))
                o_dp = _fmt_signed(float(own_by_fam.loc[fam_key, "decimal_diff_pp"]))
                ex_parts.append(f"{u_dp} pp under `displayed_half_ulp` to {o_dp} pp under `own_precision` on {fam_lbl}")
        ex_clause = f" (for example, decimal-row E4 - A3 moves from {'; '.join(ex_parts)})" if ex_parts else ""
        lines.extend(
            [
                "- **Do not read `displayed_half_ulp` as pure arithmetic tolerance sensitivity.** In MedCalc-Bench "
                "Verified, 352 of the 680 decimal cases (51.8%) store 5 decimal places in `ground_truth_answer` "
                "(e.g. `354.44444`) and 171 (25.1%) store 1, so prose answers in Open-book arithmetic (A3) rounded "
                "to 0, 1, or 2 decimals fail `displayed_half_ulp` even when correctly rounded, whereas Program-Solve "
                "(E4) returns full Python floats.",
                f"- Across all 10 primary checkpoints, **{min_a3_fewer:.1f}% to {max_a3_fewer:.1f}%** of A3 rows that "
                f"pass `published_5pct` yet fail `displayed_half_ulp` have fewer decimal places than `ground_truth_answer`, "
                f"against **{min_e4_fewer:.1f}% to {max_e4_fewer:.1f}%** for E4.",
                "- Adding a precision-matched control rule (`own_precision`: `ROUND_HALF_UP` at `min(d_pred, d_gt)` "
                "decimal places, lenient on very coarse predictions) removes most of the +20 to +30 pp jump seen under "
                f"`displayed_half_ulp` for 6 of 10 primary checkpoints{ex_clause}; the reduction is a third or less for "
                "Qwen2.5-Coder-7B, Mistral-7B-v0.3 and Phi-3.5-mini (and 43% for MedGemma-4B-it). The `own_precision` "
                "decimal gap is larger than the `published_5pct` gap for 8 of 10 checkpoints.",
                "- Large E4 losses under `displayed_half_ulp` on the five QTc calculators (`QTc Bazett Calculator`, "
                "`QTc Fridericia Calculator`, `QTc Framingham Calculator`, `QTc Hodges Calculator`, `QTc Rautaharju Calculator`), "
                "`Ideal Body Weight`, `Adjusted Body Weight`, and `Steroid Conversion Calculator` are consistent with "
                "intermediate rounding or different constants in the benchmark's gold computation rather than model "
                "calculation error; the replay places those losses in the 4th-5th decimal and does not identify the cause.",
            ]
        )

    if len(ulp) and len(rhu):
        merged_rules = ulp[["family", "a3_acc", "e4_acc", "diff_pp"]].merge(
            rhu[["family", "a3_acc", "e4_acc", "diff_pp"]],
            on="family",
            suffixes=("_ulp", "_rhu"),
        )
        diffs_ur = merged_rules[
            (merged_rules["a3_acc_ulp"] != merged_rules["a3_acc_rhu"])
            | (merged_rules["e4_acc_ulp"] != merged_rules["e4_acc_rhu"])
        ]
        if len(diffs_ur):
            desc = ", ".join(
                f"{r.family} (A3 {r.a3_acc_ulp:.2f}% vs {r.a3_acc_rhu:.2f}%)"
                for r in diffs_ur.itertuples(index=False)
            )
            lines.append(
                f"- `displayed_half_ulp` vs `displayed_round_half_up` differ only on boundary ties: {desc}."
            )
        else:
            lines.append(
                "- `displayed_half_ulp` and `displayed_round_half_up` give identical accuracies on all primary checkpoints."
            )

    # Format-flip share & decimal-row control table across all checkpoints
    p5_by_fam = gaps_df[gaps_df["rule"] == "published_5pct"].set_index("family")
    ulp_by_fam = gaps_df[gaps_df["rule"] == "displayed_half_ulp"].set_index("family")
    own_by_fam = gaps_df[gaps_df["rule"] == "own_precision"].set_index("family")
    if len(ulp_by_fam):
        lines.extend(
            [
                "",
                "## Format-flip decomposition and precision-matched control (decimal rows, 680 cases x 5 seeds = 3,400 rows)",
                "",
                "| Checkpoint | Comparator | A3 flips | A3 fewer decimals | E4 flips | E4 fewer decimals | Dec E4-A3 (5%) | Dec E4-A3 (half-ULP) | Dec E4-A3 (`own_precision`) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for fam in p5_by_fam.index:
            r5 = p5_by_fam.loc[fam]
            ru = ulp_by_fam.loc[fam]
            ro = own_by_fam.loc[fam]
            lines.append(
                f"| {r5['checkpoint']} | {r5['comparator']} | {int(ru['a3_5pct_to_ulp_flips'])} | "
                f"{ru['a3_flips_fewer_decimals_pct']:.1f}% ({int(ru['a3_flips_fewer_decimals'])}) | "
                f"{int(ru['e4_5pct_to_ulp_flips'])} | "
                f"{ru['e4_flips_fewer_decimals_pct']:.1f}% ({int(ru['e4_flips_fewer_decimals'])}) | "
                f"{_fmt_signed(float(r5['decimal_diff_pp']))} | {_fmt_signed(float(ru['decimal_diff_pp']))} | "
                f"{_fmt_signed(float(ro['decimal_diff_pp']))} |"
            )

    lines.extend(
        [
            "",
            "## Cross-check against committed verdicts and re-extraction",
            "",
            f"- `published_5pct` from committed `parsed_prediction` vs committed `is_correct` mismatches: "
            f"{comm_mismatches} across all {int(xcheck_df['n_rows'].sum()):,} scored arm-rows.",
            f"- Re-extracting `raw_prediction` via current `extract_answer_numeric` (exponent-aware) changes "
            f"{re_5} verdicts under `published_5pct`, {re_u} under `displayed_half_ulp`, {re_r} under "
            f"`displayed_round_half_up`, and {re_o} under `own_precision`.",
        ]
    )
    if len(re_rows):
        notes = [
            f"{r.family} {r.arm} (5%={r.reextract_5pct_diff}, half-ULP={r.reextract_half_ulp_diff}, "
            f"round-half-up={r.reextract_round_half_up_diff}, own_precision={r.reextract_own_precision_diff})"
            for r in re_rows.itertuples(index=False)
        ]
        lines.append("- Arms with scientific-notation re-extraction diffs: " + "; ".join(notes) + ".")

    lines.extend(
        [
            "",
            "## Full gap table (E4 - A3, all 1,100 cases, 55 calculator clusters, 10,000 bootstrap draws)",
            "",
            "| Checkpoint | Comparator | Rule | A3 (%) | E4 (%) | Diff (pp) | Cluster 95% CI | Cluster perm p |",
            "|---|---|---|---:|---:|---:|---|---:|",
        ]
    )
    for r in gaps_df.itertuples(index=False):
        lines.append(
            f"| {r.checkpoint} | {r.comparator} | {r.rule} | {r.a3_acc:.2f} | {r.e4_acc:.2f} | "
            f"{_fmt_signed(r.diff_pp)} | {r.cluster95} | {r.cluster_perm_p:.4f} |"
        )
    if "gptoss" in own_by_fam.index:
        g_own = own_by_fam.loc["gptoss"]
        ss_clause = ""
        if "gptoss_samestack" in own_by_fam.index:
            gs_own = own_by_fam.loc["gptoss_samestack"]
            ss_clause = f" (same-stack {_fmt_signed(float(gs_own['diff_pp']))} {gs_own['cluster95']})"
        lines.extend(
            [
                "",
                f"Note on `gpt-oss-120b` under `own_precision`: E4 - A3 is {_fmt_signed(float(g_own['diff_pp']))} "
                f"{g_own['cluster95']}{ss_clause}, the only interval excluding zero on the negative side. Because "
                "`own_precision` evaluates at `min(d_pred, d_gt)` and is lenient on coarser predictions, it favours "
                "A3's rounded prose over E4's full-precision floats (which also incur 4th-5th decimal losses on QTc, "
                "IBW, ABW, and Steroid Conversion that are consistent with intermediate rounding or different constants "
                "in the benchmark gold); read that negative gap as an upper bound for A3, "
                "not evidence that E4 is worse for `gpt-oss-120b`.",
            ]
        )

    dec_calcs = calcs_df[(calcs_df["family"] != "gptoss_samestack") & (calcs_df["output_type"] == "decimal")]
    if len(dec_calcs):
        mean_calc = (
            dec_calcs.groupby("calculator_name", as_index=False)[
                ["a3_shift_half_ulp_pp", "e4_shift_half_ulp_pp", "diff_shift_half_ulp_pp", "diff_shift_own_precision_pp"]
            ]
            .mean()
            .sort_values(["diff_shift_half_ulp_pp", "calculator_name"], ascending=[False, True])
        )
        lines.extend(
            [
                "",
                "## Top decimal calculators shifting E4 - A3 under `displayed_half_ulp` (mean across 10 primary checkpoints)",
                "",
                "Note: steep A3 drops here (for example `Body Mass Index (BMI)`, where A3 typically writes 1 decimal place "
                "while the benchmark gold stores 5) reflect precision-format mismatch rather than >5% arithmetic error; "
                "compare the `own_precision` gap shift alongside.",
                "",
                "| Calculator | Mean A3 shift half-ULP (pp) | Mean E4 shift half-ULP (pp) | Mean gap shift half-ULP (pp) | Mean gap shift `own_precision` (pp) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for r in mean_calc.head(10).itertuples(index=False):
            lines.append(
                f"| {r.calculator_name} | {_fmt_signed(r.a3_shift_half_ulp_pp)} | "
                f"{_fmt_signed(r.e4_shift_half_ulp_pp)} | {_fmt_signed(r.diff_shift_half_ulp_pp)} | "
                f"{_fmt_signed(r.diff_shift_own_precision_pp)} |"
            )

        e4_drops = (
            dec_calcs.groupby("calculator_name", as_index=False)[["e4_shift_half_ulp_pp", "e4_shift_own_precision_pp"]]
            .mean()
            .sort_values(["e4_shift_half_ulp_pp", "calculator_name"], ascending=[True, True])
        )
        lines.extend(
            [
                "",
                "## Calculators with largest mean E4 shift under `displayed_half_ulp` (benchmark gold disagreement)",
                "",
                "The large E4 losses on the five QTc calculators (`QTc Bazett Calculator`, `QTc Fridericia Calculator`, "
                "`QTc Framingham Calculator`, `QTc Hodges Calculator`, `QTc Rautaharju Calculator`), `Ideal Body Weight`, "
                "`Adjusted Body Weight`, and `Steroid Conversion Calculator` sit in the 4th-5th decimal and are consistent "
                "with intermediate rounding or different constants in the benchmark's gold computation; the replay does "
                "not identify which. E4 evaluates the supplied continuous formula directly in Python.",
                "",
                "| Calculator | Mean E4 shift half-ULP (pp) | Mean E4 shift `own_precision` (pp) |",
                "|---|---:|---:|",
            ]
        )
        for r in e4_drops.head(10).itertuples(index=False):
            lines.append(
                f"| {r.calculator_name} | {_fmt_signed(r.e4_shift_half_ulp_pp)} | {_fmt_signed(r.e4_shift_own_precision_pp)} |"
            )

    lines.extend(
        [
            "",
            "Full tables: `precision_gaps.csv` and `per_calculator_deltas.csv`.",
            "",
        ]
    )
    (out_dir / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", nargs="?", default=str(DEFAULT_OUT))
    ap.add_argument("--experiments-root", default=str(DEFAULT_EXP_ROOT))
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    exp_root = Path(args.experiments_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    gaps_df, calcs_df, xcheck_df = analyse_replay(
        exp_root=exp_root,
        families=args.families,
        draws=args.draws,
        seed=args.seed,
    )
    gaps_df.to_csv(out_dir / "precision_gaps.csv", index=False, lineterminator="\n")
    calcs_df.to_csv(out_dir / "per_calculator_deltas.csv", index=False, lineterminator="\n")
    write_results_md(out_dir, gaps_df, calcs_df, xcheck_df)

    sub = gaps_df[gaps_df["family"].isin(KEY_SUMMARY_FAMILIES)]
    if len(sub):
        print(sub[["family", "rule", "a3_acc", "e4_acc", "diff_pp", "cluster95", "cluster_perm_p"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
