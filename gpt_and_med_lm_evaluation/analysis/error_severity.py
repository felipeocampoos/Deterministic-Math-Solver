"""Describe how far wrong answers miss, rather than only whether they miss.

Reads the canonical per-case CSVs for Open-book arithmetic (A3), the two
library-first arms (A5 and AR), and Program-Solve (E4), with no model calls.
Gold-Solve (A4) is not a run and has no prediction rows: it is exact on the
covered IDs by construction and abstains elsewhere, so there is no wrong
numeric value whose magnitude can be measured.
For every wrong case-seed row it reports one of:

* decimal: signed relative error when the gold value is non-zero;
* integer or zero-gold decimal: absolute numeric error;
* calendar date or gestational age: absolute error in days; or
* no scorable value.

The disjoint severity bins are descriptive. ``reference_band_crossing`` is a
separate, deliberately conservative proxy: it is evaluated only for
calculators listed in ``analysis/reference_band_thresholds.csv``, which
records each calculator's input-independent interpretation cut-points and
their ``band_provenance``. Twelve calculators are ``prompt-derived``: their
cut-points are stated in the repository formula catalogue the models were
shown, so they are not independent of what was asked of the models. The five
QTc calculators are ``clinical-standard``: the 500 ms prolongation threshold is
a clinical convention that their prompt text does not state. Every band table
carries ``band_provenance`` (per calculator, or the set present in an
aggregate row). The bands are not a validated clinical harm endpoint.
Independent sourcing (the original calculator papers, or a clinician's view of
what would change management) is left as a separate manual task.

``headline_summary.csv`` splits every wrong row into exactly one of
``no_scorable_value``, ``decimal_scorable_wrong`` (non-zero gold, relative
error), ``zero_gold_decimal_scorable_wrong`` (zero gold, absolute error),
``integer_scorable_wrong`` and ``date_scorable_wrong``; the script raises if
the five do not sum to ``wrong_rows``.

Because the arms miss different cases, the all-error distributions are not a
causal arm comparison. Two companion tables limit composition artifacts:
``paired_a3_e4.csv`` uses only case-seed rows where both arms are wrong and
scorable, while ``calculator_standardized_a3_e4.csv`` gives each shared
calculator equal weight. ``coverage_summary.csv`` separates the library
arms' unsupported-calculator abstentions from failures on covered cases.

Run from any directory:

  python gpt_and_med_lm_evaluation/analysis/error_severity.py [out_dir]

Inputs are resolved against gpt_and_med_lm_evaluation/; the default output
directory is gpt_and_med_lm_evaluation/output/experiments/error_severity/.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from formulate_failure_buckets import assert_arm_config
from paper_paired_stats import _CONFIG_COLS, result_files
from tool_calculators import has_tool_calculator


EVAL_DIR = Path(__file__).resolve().parents[1]
ROOT = EVAL_DIR / "output" / "experiments"
# Allowed band_provenance labels in the thresholds table: "prompt-derived" when the
# cut-points are in the formula text the models were shown, "clinical-standard" when
# they are a clinical convention the prompt does not state.
BAND_PROVENANCES = ("prompt-derived", "clinical-standard")
# Fewer scorable rows than this and a crossing percentage is flagged, not hidden.
LOW_N = 20
# The Qwen-32B paired E4 vs A3 gap is dominated by repeated FIB-4 scale/unit errors, so it is also reported without it.
OUTLIER_CALCULATOR = "Fibrosis-4"
THRESHOLDS = EVAL_DIR / "analysis" / "reference_band_thresholds.csv"
# Headline breakdown columns and the metric_kind each one counts; together they partition wrong_rows.
BREAKDOWN = {
    "no_scorable_value": "no scorable value",
    "decimal_scorable_wrong": "relative_pct",
    "zero_gold_decimal_scorable_wrong": "zero_gold_absolute",
    "integer_scorable_wrong": "integer_points",
    "date_scorable_wrong": "date_days",
}
FAMILIES = [
    ("qwen", "Qwen2.5-7B"),
    ("qwen32b", "Qwen2.5-32B-AWQ"),
    ("mistral", "Mistral-7B-v0.3"),
    ("phi35", "Phi-3.5-mini"),
]
ARMS = [
    ("A3", "Open-book arithmetic"),
    ("A5", "Extract-Solve library"),
    ("AR", "Extract-Solve recalled"),
    ("E4", "Program-Solve"),
]
COLS = [
    "id",
    "seed",
    "is_correct",
    "calculator_name",
    "output_type",
    "parsed_prediction",
    "ground_truth_answer",
]
RULES = [
    ("decimal_nonzero_gold", "signed relative error, percent",
     "sign flip; else predicted 0, >=10x over or >=10x under; else 5-25%, 25-100%, or >100%"),
    ("decimal_zero_gold", "absolute error in native units",
     "<=1, >1-<5, or >=5; never divide by zero"),
    ("integer", "absolute score-point error", "<=1, >1-<5, or >=5"),
    ("calendar_date", "absolute calendar-day error",
     "0 days (normalization mismatch), 1-6 days, 7-30 days, or >30 days"),
    ("gestational_age", "absolute duration error in days",
     "0 days (normalization mismatch), 1-6 days, 7-30 days, or >30 days"),
    ("unparseable_or_absent", "none", "no scorable value"),
]


def _number(value) -> Optional[float]:
    """A finite float, or None for an absent/non-numeric cell."""
    if pd.isna(value):
        return None
    try:
        parsed = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def _duration_days(value) -> Optional[int]:
    """Canonical gestational-age strings such as 14w2d (or the raw tuple)."""
    if pd.isna(value):
        return None
    text = str(value)
    weeks = re.search(r"(\d+)\s*w(?:eeks?)?", text, re.IGNORECASE)
    days = re.search(r"(\d+)\s*d(?:ays?)?", text, re.IGNORECASE)
    if weeks and days:
        return 7 * int(weeks.group(1)) + int(days.group(1))
    return None


# A date must state day, month and year. pd.to_datetime fills missing parts from
# today's date, so a bare "2026" would otherwise become a real timestamp; the same
# guard run_medcalc_bench_free_text.normalize_date_like carries for hallucinated years.
_FULL_DATE = re.compile(
    r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\.?,?\s+\d{4}"
)
_YEAR_RANGE = (1900, 2100)


def _calendar_date(value) -> Optional[pd.Timestamp]:
    """A full calendar date within a plausible year range, or None."""
    if pd.isna(value) or not _FULL_DATE.search(str(value)):
        return None
    try:
        parsed = pd.to_datetime(value, errors="coerce")
    except (OverflowError, ValueError):
        return None
    if pd.isna(parsed) or not _YEAR_RANGE[0] <= parsed.year <= _YEAR_RANGE[1]:
        return None
    return parsed


def date_error_days(prediction, gold) -> Optional[int]:
    """Absolute calendar-date or gestational-age error in days; None when either side is not a full date."""
    pred_duration, gold_duration = _duration_days(prediction), _duration_days(gold)
    if pred_duration is not None and gold_duration is not None:
        return abs(pred_duration - gold_duration)
    pred_date, gold_date = _calendar_date(prediction), _calendar_date(gold)
    if pred_date is None or gold_date is None:
        return None
    return abs(int((pred_date - gold_date).days))


def decimal_bin(abs_relative: float, sign_flip: bool, order_of_magnitude: bool,
                prediction: Optional[float] = None) -> str:
    """Disjoint bins for non-zero-gold decimal errors.

    The order-of-magnitude bin is split by failure mode: overshoot (prediction at least 10x the gold),
    undershoot (at most a tenth of it, still non-zero), and a prediction of exactly zero."""
    if sign_flip:
        return "sign flip"
    if order_of_magnitude:
        if prediction == 0:
            return "predicted 0"
        return ">=10x over" if abs_relative >= 1 else ">=10x under"
    if abs_relative < 0.25:
        return "5-25%"
    if abs_relative <= 1.0:
        return "25-100%"
    return ">100%"


def absolute_bin(error: float, kind: str) -> str:
    if kind == "date_days":
        if error == 0:
            return "0 days"
        if error < 7:
            return "1-6 days"
        if error <= 30:
            return "7-30 days"
        return ">30 days"
    if error <= 1:
        return "<=1"
    if error < 5:
        return ">1-<5"
    return ">=5"


def parse_thresholds(path: Path = THRESHOLDS) -> dict[str, list[tuple[float, bool]]]:
    table = pd.read_csv(path)
    if table.calculator_name.duplicated().any():
        duplicates = sorted(table.loc[table.calculator_name.duplicated(), "calculator_name"])
        raise ValueError(f"duplicate reference-band calculators: {duplicates}")
    parsed = {}
    for row in table.itertuples():
        points = [float(x) for x in str(row.cutpoints).split(";") if x.strip()]
        equality_text = [str(x).strip().lower() for x in str(row.higher_at_equal).split(";") if x.strip()]
        equality = [x == "true" for x in equality_text]
        if not points or len(points) != len(set(points)) or not all(np.isfinite(points)):
            raise ValueError(f"invalid cut-points for {row.calculator_name}: {points}")
        if len(equality) != len(points):
            raise ValueError(
                f"{row.calculator_name}: higher_at_equal must have one value per cut-point"
            )
        if any(x not in {"true", "false"} for x in equality_text):
            raise ValueError(f"{row.calculator_name}: higher_at_equal must be true or false")
        parsed[row.calculator_name] = sorted(zip(points, equality))
    return parsed


def parse_band_provenance(path: Path = THRESHOLDS) -> dict[str, str]:
    """Per-calculator band_provenance from the thresholds table; every row must carry an allowed label."""
    table = pd.read_csv(path)
    if "band_provenance" not in table.columns:
        raise ValueError(f"{path} has no band_provenance column")
    labels = table.band_provenance.fillna("").astype(str).str.strip()
    bad = sorted(table.loc[~labels.isin(BAND_PROVENANCES), "calculator_name"])
    if bad:
        raise ValueError(f"band_provenance must be one of {BAND_PROVENANCES}; invalid for {bad}")
    return dict(zip(table.calculator_name, labels))


def _provenance_of(calculators: Iterable[str], provenance: dict[str, str]) -> list[str]:
    missing = sorted(set(calculators) - set(provenance))
    if missing:
        raise ValueError(f"no band_provenance for reference-band calculators: {missing}")
    return [provenance[name] for name in calculators]


def _provenance_set(calculators: Iterable[str], provenance: dict[str, str]) -> str:
    """The provenance labels present in an aggregate row, sorted and joined with ';' (empty if none)."""
    return ";".join(sorted(set(_provenance_of(list(calculators), provenance))))


def crosses_reference_band(prediction: Optional[float], gold: Optional[float],
                           cutpoints: Optional[Iterable]) -> Optional[bool]:
    """Whether prediction and gold fall in different cut-point-defined bands."""
    if prediction is None or gold is None or cutpoints is None:
        return None
    points = [
        point if isinstance(point, tuple) else (point, True)
        for point in cutpoints
    ]

    def band(value):
        return sum(value >= point if at_equal else value > point
                   for point, at_equal in points)

    return band(prediction) != band(gold)


def severity(row, thresholds: dict[str, list[tuple[float, bool]]]) -> dict:
    """Severity fields for one wrong row."""
    pred, gold = _number(row.parsed_prediction), _number(row.ground_truth_answer)
    base = dict(
        metric_kind="no scorable value",
        signed_error=np.nan,
        absolute_error=np.nan,
        relative_error_pct=np.nan,
        severity_bin="no scorable value",
        sign_flip=False,
        order_of_magnitude=False,
        reference_band_available=row.calculator_name in thresholds,
        reference_band_crossing=None,
    )
    if row.output_type == "date":
        error = date_error_days(row.parsed_prediction, row.ground_truth_answer)
        if error is None:
            return base
        return {
            **base,
            "metric_kind": "date_days",
            "absolute_error": float(error),
            "severity_bin": absolute_bin(float(error), "date_days"),
        }
    if pred is None or gold is None:
        return base
    crossing = crosses_reference_band(pred, gold, thresholds.get(row.calculator_name))
    if row.output_type == "decimal" and gold != 0:
        relative = (pred - gold) / abs(gold)
        sign_flip = pred * gold < 0
        ratio = abs(pred / gold)
        order = not sign_flip and (ratio >= 10 or ratio <= 0.1)
        return {
            **base,
            "metric_kind": "relative_pct",
            "signed_error": 100 * relative,
            "absolute_error": 100 * abs(relative),
            "relative_error_pct": 100 * relative,
            "severity_bin": decimal_bin(abs(relative), sign_flip, order, pred),
            "sign_flip": sign_flip,
            "order_of_magnitude": order,
            "reference_band_crossing": crossing,
        }
    kind = "integer_points" if row.output_type == "integer" else "zero_gold_absolute"
    error = pred - gold
    return {
        **base,
        "metric_kind": kind,
        "signed_error": error,
        "absolute_error": abs(error),
        "severity_bin": absolute_bin(abs(error), kind),
        "reference_band_crossing": crossing,
    }


def load_arm(family: str, arm: str) -> pd.DataFrame:
    root = ROOT / f"medcalc_bench_decomp_ladder_{family}"
    paths = result_files(root, arm, "all")
    if not paths:
        raise FileNotFoundError(f"no result files for {family} {arm}")
    frame = pd.concat([
        pd.read_csv(path, usecols=lambda c: c in COLS or c in _CONFIG_COLS) for path in paths
    ])
    frame = frame.drop_duplicates(["seed", "id"], keep="last")
    assert_arm_config(frame, arm, source=f"{root}/{arm}")
    frame = frame[COLS].copy()
    if len(frame) != 5500 or frame.seed.nunique() != 5 or frame.id.nunique() != 1100:
        raise AssertionError(
            f"{family} {arm}: expected 5,500 rows, five seeds and 1,100 ids; "
            f"found {len(frame)}, {frame.seed.nunique()}, {frame.id.nunique()}"
        )
    frame["is_correct"] = frame.is_correct.astype(bool)
    return frame


def analyse() -> pd.DataFrame:
    thresholds = parse_thresholds()
    rows = []
    calculators = set()
    for family, checkpoint in FAMILIES:
        for arm, arm_name in ARMS:
            frame = load_arm(family, arm)
            calculators.update(frame.calculator_name)
            frame["supported"] = frame.calculator_name.map(has_tool_calculator)
            population = frame.groupby("supported").size()
            wrong = frame[~frame.is_correct].copy()
            wrong["population_rows"] = wrong.supported.map(population)
            values = [severity(row, thresholds) for row in wrong.itertuples()]
            measured = pd.DataFrame(values, index=wrong.index)
            wrong = pd.concat([wrong, measured], axis=1)
            wrong["family"] = family
            wrong["checkpoint"] = checkpoint
            wrong["arm"] = arm
            wrong["arm_name"] = arm_name
            rows.append(wrong)
    unknown = sorted(set(thresholds) - calculators)
    if unknown:
        raise AssertionError(f"reference-band calculators absent from the canonical rows: {unknown}")
    return pd.concat(rows, ignore_index=True)


def summaries(rows: pd.DataFrame, provenance: Optional[dict[str, str]] = None):
    """Headline, severity, stats and band tables.

    ``provenance`` maps calculator name to band_provenance; by default it is read from
    ``analysis/reference_band_thresholds.csv``.
    """
    if provenance is None:
        provenance = parse_band_provenance()
    keys = ["family", "checkpoint", "arm", "arm_name", "output_type"]
    totals = rows.groupby(keys).size().rename("wrong_rows")
    severity = (
        rows.groupby(keys + ["metric_kind", "severity_bin"])
        .size().rename("count").reset_index()
        .merge(totals.reset_index(), on=keys)
    )
    severity["pct_of_wrong"] = (100 * severity["count"] / severity["wrong_rows"]).round(2)

    stats = (
        rows.groupby(keys + ["metric_kind"])
        .agg(
            wrong_rows=("id", "size"),
            scorable_rows=("absolute_error", "count"),
            median_absolute_error=("absolute_error", "median"),
            p90_absolute_error=("absolute_error", lambda x: x.quantile(0.9)),
            sign_flips=("sign_flip", "sum"),
            order_of_magnitude=("order_of_magnitude", "sum"),
        )
        .reset_index()
    )
    for col in ("median_absolute_error", "p90_absolute_error"):
        stats[col] = stats[col].round(3)

    calculator_stats = (
        rows.groupby(
            [
                "family",
                "checkpoint",
                "arm",
                "arm_name",
                "calculator_name",
                "output_type",
                "metric_kind",
            ]
        )
        .agg(
            wrong_rows=("id", "size"),
            scorable_rows=("absolute_error", "count"),
            median_absolute_error=("absolute_error", "median"),
            p90_absolute_error=("absolute_error", lambda x: x.quantile(0.9)),
            sign_flips=("sign_flip", "sum"),
            order_of_magnitude=("order_of_magnitude", "sum"),
        )
        .reset_index()
    )
    for col in ("median_absolute_error", "p90_absolute_error"):
        calculator_stats[col] = calculator_stats[col].round(3)

    eligible = rows[rows.reference_band_available].copy()
    band = (
        eligible.groupby(["family", "checkpoint", "arm", "arm_name"])
        .agg(
            wrong_rows_with_reference=("id", "size"),
            scorable_rows_with_reference=("reference_band_crossing", "count"),
            reference_band_crossings=("reference_band_crossing", "sum"),
        )
        .reset_index()
    )
    for col in (
        "wrong_rows_with_reference",
        "scorable_rows_with_reference",
        "reference_band_crossings",
    ):
        band[col] = pd.to_numeric(band[col])
    band["crossing_pct"] = (
        100
        * band.reference_band_crossings
        / band.scorable_rows_with_reference.replace(0, np.nan)
    ).round(2)
    band["low_n"] = band.scorable_rows_with_reference < LOW_N
    band_labels = (
        eligible.groupby(["family", "checkpoint", "arm", "arm_name"])
        .calculator_name.agg(lambda names: _provenance_set(names, provenance))
        .rename("band_provenance")
        .reset_index()
    )
    band = band.merge(band_labels, on=["family", "checkpoint", "arm", "arm_name"], how="left")

    per_calculator = (
        eligible.groupby(
            ["family", "checkpoint", "arm", "arm_name", "calculator_name", "output_type"]
        )
        .agg(
            wrong_rows=("id", "size"),
            scorable_rows=("reference_band_crossing", "count"),
            reference_band_crossings=("reference_band_crossing", "sum"),
        )
        .reset_index()
    )
    for col in ("wrong_rows", "scorable_rows", "reference_band_crossings"):
        per_calculator[col] = pd.to_numeric(per_calculator[col])
    per_calculator["crossing_pct"] = (
        100
        * per_calculator.reference_band_crossings
        / per_calculator.scorable_rows.replace(0, np.nan)
    ).round(2)
    per_calculator["low_n"] = per_calculator.scorable_rows < LOW_N
    per_calculator["band_provenance"] = _provenance_of(list(per_calculator.calculator_name), provenance)

    headline_rows = []
    group_keys = ["family", "checkpoint", "arm", "arm_name"]
    for key, group in rows.groupby(group_keys, sort=False):
        relative = group[group.metric_kind == "relative_pct"]
        zero_gold = group[group.metric_kind == "zero_gold_absolute"]
        integer = group[group.metric_kind == "integer_points"]
        dates = group[group.metric_kind == "date_days"]
        no_value = int((group.metric_kind == "no scorable value").sum())
        with_band = group[group.reference_band_available.astype(bool)]
        band_group = with_band[with_band.reference_band_crossing.notna()]
        headline_rows.append(
            dict(
                **dict(zip(group_keys, key)),
                wrong_rows=len(group),
                no_scorable_value=no_value,
                no_scorable_value_pct=round(100 * no_value / len(group), 2),
                decimal_scorable_wrong=len(relative),
                decimal_median_abs_error_pct=(
                    round(float(relative.absolute_error.median()), 2) if len(relative) else np.nan
                ),
                decimal_order_of_magnitude=int(relative.order_of_magnitude.sum()),
                decimal_order_of_magnitude_pct=(
                    round(100 * float(relative.order_of_magnitude.mean()), 2)
                    if len(relative) else np.nan
                ),
                decimal_sign_flips=int(relative.sign_flip.sum()),
                decimal_sign_flip_pct=(
                    round(100 * float(relative.sign_flip.mean()), 2)
                    if len(relative) else np.nan
                ),
                zero_gold_decimal_scorable_wrong=len(zero_gold),
                zero_gold_decimal_median_abs_error=(
                    round(float(zero_gold.absolute_error.median()), 2) if len(zero_gold) else np.nan
                ),
                integer_scorable_wrong=len(integer),
                integer_median_abs_points=(
                    round(float(integer.absolute_error.median()), 2) if len(integer) else np.nan
                ),
                date_scorable_wrong=len(dates),
                date_median_abs_days=(
                    round(float(dates.absolute_error.median()), 2) if len(dates) else np.nan
                ),
                band_provenance=_provenance_set(with_band.calculator_name, provenance),
                reference_band_scorable=len(band_group),
                reference_band_low_n=len(band_group) < LOW_N,
                reference_band_crossings=int(band_group.reference_band_crossing.sum()),
                reference_band_crossing_pct=(
                    round(100 * float(band_group.reference_band_crossing.mean()), 2)
                    if len(band_group) else np.nan
                ),
            )
        )
    headline = pd.DataFrame(headline_rows)
    check_breakdown(headline)
    return headline, severity, stats, calculator_stats, band, per_calculator


def check_breakdown(headline: pd.DataFrame) -> None:
    """Raise unless every headline row's breakdown columns sum to wrong_rows."""
    if headline.empty:
        return
    parts = headline[list(BREAKDOWN)].sum(axis=1)
    bad = headline.loc[parts != headline.wrong_rows]
    if not bad.empty:
        detail = bad[["family", "arm", "wrong_rows"]].assign(breakdown_sum=parts[bad.index])
        raise AssertionError(
            "headline breakdown does not sum to wrong_rows (an unhandled metric_kind?):\n"
            + detail.to_string(index=False)
        )


def coverage_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Wrong/no-value rates split by deterministic-library coverage."""
    keys = ["family", "checkpoint", "arm", "arm_name", "supported"]
    out = (
        rows.groupby(keys)
        .agg(
            population_rows=("population_rows", "first"),
            wrong_rows=("id", "size"),
            no_scorable_value=("metric_kind", lambda x: (x == "no scorable value").sum()),
        )
        .reset_index()
    )
    out["wrong_pct"] = (100 * out.wrong_rows / out.population_rows).round(2)
    out["no_scorable_value_pct_of_wrong"] = (
        100 * out.no_scorable_value / out.wrong_rows
    ).round(2)
    return out


def paired_a3_e4(rows: pd.DataFrame) -> pd.DataFrame:
    """Case-seed-matched severity where A3 and E4 are both wrong and scorable.

    This is intentionally separate from the all-error summaries: it controls
    case composition, but conditions on both arms being wrong and therefore
    does not estimate an overall treatment effect.
    """
    keys = [
        "family", "checkpoint", "id", "seed", "calculator_name",
        "output_type", "metric_kind",
    ]
    cols = keys + ["absolute_error"]
    a3 = rows[(rows.arm == "A3") & rows.absolute_error.notna()][cols]
    e4 = rows[(rows.arm == "E4") & rows.absolute_error.notna()][cols]
    matched = a3.merge(e4, on=keys, suffixes=("_a3", "_e4"), validate="one_to_one")
    matched["difference_e4_minus_a3"] = (
        matched.absolute_error_e4 - matched.absolute_error_a3
    )
    matched["e4_larger"] = matched.difference_e4_minus_a3 > 0
    matched["equal"] = matched.difference_e4_minus_a3 == 0
    group_keys = ["family", "checkpoint", "output_type", "metric_kind"]
    return (
        matched.groupby(group_keys)
        .agg(
            paired_case_seed=("id", "size"),
            paired_cases=("id", "nunique"),
            calculators=("calculator_name", "nunique"),
            a3_median_absolute_error=("absolute_error_a3", "median"),
            e4_median_absolute_error=("absolute_error_e4", "median"),
            median_paired_difference=("difference_e4_minus_a3", "median"),
            e4_larger_count=("e4_larger", "sum"),
            equal_count=("equal", "sum"),
        )
        .reset_index()
        .assign(
            e4_larger_pct=lambda d: (100 * d.e4_larger_count / d.paired_case_seed).round(2)
        )
        .round({
            "a3_median_absolute_error": 3,
            "e4_median_absolute_error": 3,
            "median_paired_difference": 3,
        })
    )


def calculator_standardized_a3_e4(rows: pd.DataFrame) -> pd.DataFrame:
    """Equal-calculator descriptive comparison on shared scorable strata."""
    scorable = rows[
        rows.arm.isin(["A3", "E4"]) & rows.absolute_error.notna()
    ]
    medians = (
        scorable.groupby(
            [
                "family", "checkpoint", "calculator_name",
                "output_type", "metric_kind", "arm",
            ]
        )
        .absolute_error.median()
        .unstack("arm")
        .dropna(subset=["A3", "E4"])
        .reset_index()
    )
    medians["difference_e4_minus_a3"] = medians.E4 - medians.A3
    medians["e4_larger"] = medians.difference_e4_minus_a3 > 0
    keys = ["family", "checkpoint", "output_type", "metric_kind"]
    return (
        medians.groupby(keys)
        .agg(
            shared_calculators=("calculator_name", "size"),
            a3_median_of_calculator_medians=("A3", "median"),
            e4_median_of_calculator_medians=("E4", "median"),
            median_calculator_difference=("difference_e4_minus_a3", "median"),
            calculators_e4_larger=("e4_larger", "sum"),
        )
        .reset_index()
        .assign(
            calculators_e4_larger_pct=lambda d: (
                100 * d.calculators_e4_larger / d.shared_calculators
            ).round(2)
        )
        .round({
            "a3_median_of_calculator_medians": 3,
            "e4_median_of_calculator_medians": 3,
            "median_calculator_difference": 3,
        })
    )


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "error_severity")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(RULES, columns=["case_type", "metric", "bins"]).to_csv(
        out / "severity_rule_set.csv", index=False
    )
    rows = analyse()
    headline, severity, stats, calculator_stats, band, per_calculator = summaries(rows)
    coverage = coverage_summary(rows)
    paired = paired_a3_e4(rows)
    paired_without_outlier = paired_a3_e4(
        rows[~rows.calculator_name.str.contains(OUTLIER_CALCULATOR, regex=False)]
    )
    standardized = calculator_standardized_a3_e4(rows)
    headline.to_csv(out / "headline_summary.csv", index=False)
    severity.to_csv(out / "severity_bins.csv", index=False)
    stats.to_csv(out / "severity_stats.csv", index=False)
    calculator_stats.to_csv(out / "severity_by_calculator.csv", index=False)
    band.to_csv(out / "reference_band_summary.csv", index=False)
    per_calculator.to_csv(out / "reference_band_by_calculator.csv", index=False)
    coverage.to_csv(out / "coverage_summary.csv", index=False)
    paired.to_csv(out / "paired_a3_e4.csv", index=False)
    paired_without_outlier.to_csv(out / "paired_a3_e4_without_fib4.csv", index=False)
    standardized.to_csv(out / "calculator_standardized_a3_e4.csv", index=False)
    print(
        severity.pivot_table(
            index=["checkpoint", "arm"], columns="severity_bin", values="count",
            aggfunc="sum", fill_value=0,
        ).to_string()
    )
    print("\nReference-band crossing proxy")
    print(band.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
