"""Answers the benchmark scores correct that still fall in a different clinical band from the gold value.

``error_severity.py`` (#167) applies the reference-band crossing rule to wrong rows only. A decimal answer inside
the benchmark's 5% tolerance is scored correct even when it sits on the other side of a clinical cut-point from the
gold value (for example gold 11.8 and answer 12.3 for Anion Gap, cut-point 12). This script applies the same rule,
with the same cut-points, to the correct rows of Open-book arithmetic (A3) and Program-Solve (E4) in the four
#167 checkpoints, with no model calls.

Cut-point sets:

* ``primary``: ``analysis/reference_band_thresholds.csv``, as in #167;
* ``clinician_decision`` and ``clinician_three_tier``: the primary set with the calculators the clinician of #247
  changed replaced by the decision cut-point or by the three-tier variant
  (``analysis/reference_band_clinician_review.csv``).

Only decimal-scored calculators can cross while correct: an integer score is correct only on an exact match, so
the integer calculators are reported with ``can_cross`` false and no rows.

``rounding_only`` marks a crossing whose prediction equals the gold value rounded to the prediction's decimals (an
answer correctly rounded across a cut-point). Decimals are read from the parsed numeric value, so trailing zeros
written by the model are not counted.

Outputs under ``output/experiments/error_severity/``:

* ``correct_band_crossing_summary.csv``: per cut-point set, family, arm and calculator, plus pooled rows;
* ``correct_band_crossing_rows.csv``: every crossing row;
* ``correct_band_crossing_review.csv``: one row per unique (case, calculator, prediction) across families, arms
  and seeds, with blank columns for a clinician's review.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/correct_band_crossing.py
"""
from __future__ import annotations

import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import error_severity as es  # noqa: E402
import reference_band_clinician as rbc  # noqa: E402

OUT_DIR = es.ROOT / "error_severity"
ARMS = [("A3", "Open-book arithmetic"), ("E4", "Program-Solve")]
INTEGER_REASON = "integer score: correct only on an exact match, so it cannot cross while correct"


def cutpoint_sets(thresholds: dict, review: pd.DataFrame) -> dict[str, dict[str, list[tuple[float, bool]]]]:
    """Primary set plus one set per clinician variant (changed calculators replaced, the rest as primary)."""
    sets = {"primary": thresholds}
    by_variant: dict[str, dict] = {}
    for calculator, variant, points in rbc.variants(review):
        by_variant.setdefault(variant, {})[calculator] = points
    names = {"decision_cutpoint": "clinician_decision", "three_tier_plus_decision_cutpoint": "clinician_three_tier"}
    for variant, changed in by_variant.items():
        merged = dict(thresholds)
        merged.update(changed)
        sets[names.get(variant, f"clinician_{variant}")] = merged
    return sets


def band_index(value: float, points: Iterable[tuple[float, bool]]) -> int:
    """Number of cut-points at or below the value, with the same equality rule as ``crosses_reference_band``."""
    return sum(value >= point if at_equal else value > point for point, at_equal in points)


def decimals_of(value: float) -> int:
    """Decimals of a parsed numeric value (trailing zeros dropped)."""
    exponent = Decimal(repr(float(value))).normalize().as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def rounding_only(prediction: float, gold: float) -> bool:
    """Whether the prediction equals the gold value rounded half-up to the prediction's decimals."""
    unit = Decimal(10) ** -decimals_of(prediction)
    gold_rounded = Decimal(repr(float(gold))).quantize(unit, rounding=ROUND_HALF_UP)
    return Decimal(repr(float(prediction))).quantize(unit, rounding=ROUND_HALF_UP) == gold_rounded


def crossing_rows(frame: pd.DataFrame, points_by_calc: dict) -> pd.DataFrame:
    """Every correct, decimal, band-calculator row of one arm, with its crossing fields."""
    rows = []
    sub = frame[frame.is_correct & frame.calculator_name.isin(points_by_calc) & (frame.output_type == "decimal")]
    for row in sub.itertuples():
        pred, gold = es._number(row.parsed_prediction), es._number(row.ground_truth_answer)
        if pred is None or gold is None:
            continue
        points = points_by_calc[row.calculator_name]
        crossed = es.crosses_reference_band(pred, gold, points)
        nearest = min((p for p, _ in points), key=lambda p: abs(gold - p))
        rows.append(dict(
            id=row.id, seed=row.seed, calculator_name=row.calculator_name,
            gold=gold, prediction=pred,
            gold_band=band_index(gold, points), prediction_band=band_index(pred, points),
            crossing=bool(crossed),
            cutpoints=";".join(f"{p:g}" for p, _ in points),
            nearest_cutpoint=nearest,
            gold_distance_to_cutpoint=abs(gold - nearest),
            gold_distance_to_cutpoint_pct=(abs(gold - nearest) / abs(gold) * 100.0) if gold else float("nan"),
            relative_error_pct=((pred - gold) / abs(gold) * 100.0) if gold else float("nan"),
            prediction_decimals=decimals_of(pred),
            rounding_only=bool(crossed) and rounding_only(pred, gold),
        ))
    return pd.DataFrame(rows)


def analyse(loader=es.load_arm, families=es.FAMILIES, arms=ARMS,
            thresholds: Optional[dict] = None, review: Optional[pd.DataFrame] = None):
    """(scored rows, summary) for every cut-point set, family and arm."""
    thresholds = es.parse_thresholds() if thresholds is None else thresholds
    review = rbc.parse_review() if review is None else review
    sets = cutpoint_sets(thresholds, review)
    scored, summary = [], []
    for family, checkpoint in families:
        for arm, arm_name in arms:
            frame = loader(family, arm)
            types = frame.groupby("calculator_name").output_type.first()
            for set_name, points_by_calc in sets.items():
                rows = crossing_rows(frame, points_by_calc)
                if not rows.empty:
                    rows.insert(0, "cutpoint_set", set_name)
                    rows.insert(1, "family", family)
                    rows.insert(2, "checkpoint", checkpoint)
                    rows.insert(3, "arm", arm)
                    rows.insert(4, "arm_name", arm_name)
                    scored.append(rows)
                for calculator in sorted(points_by_calc):
                    calc_rows = rows[rows.calculator_name == calculator] if not rows.empty else rows
                    decimal = types.get(calculator) == "decimal"
                    n = len(calc_rows)
                    crossings = int(calc_rows.crossing.sum()) if n else 0
                    summary.append(dict(
                        cutpoint_set=set_name, family=family, checkpoint=checkpoint, arm=arm, arm_name=arm_name,
                        calculator_name=calculator,
                        cutpoints=";".join(f"{p:g}" for p, _ in points_by_calc[calculator]),
                        can_cross=decimal, note="" if decimal else INTEGER_REASON,
                        correct_scorable_rows=n, crossing_rows=crossings,
                        crossing_pct=round(100.0 * crossings / n, 2) if n else float("nan"),
                        rounding_only_rows=int(calc_rows.rounding_only.sum()) if n else 0,
                    ))
    scored = pd.concat(scored, ignore_index=True) if scored else pd.DataFrame()
    summary = pd.DataFrame(summary)
    return scored, add_pooled(summary)


def add_pooled(summary: pd.DataFrame) -> pd.DataFrame:
    """Append, per cut-point set, family and arm, a row pooled over the calculators that can cross."""
    pooled = []
    keys = ["cutpoint_set", "family", "checkpoint", "arm", "arm_name"]
    for key, group in summary[summary.can_cross].groupby(keys, sort=False):
        n, c = int(group.correct_scorable_rows.sum()), int(group.crossing_rows.sum())
        pooled.append(dict(zip(keys, key), calculator_name="ALL decimal band calculators", cutpoints="",
                           can_cross=True, note="", correct_scorable_rows=n, crossing_rows=c,
                           crossing_pct=round(100.0 * c / n, 2) if n else float("nan"),
                           rounding_only_rows=int(group.rounding_only_rows.sum())))
    return pd.concat([summary, pd.DataFrame(pooled)], ignore_index=True)


def review_sheet(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per unique (case, calculator, prediction) crossing under any cut-point set, for a clinician."""
    cross = scored[scored.crossing]
    if cross.empty:
        return pd.DataFrame()
    out = []
    for (case_id, calculator, pred), group in cross.groupby(["id", "calculator_name", "prediction"], sort=True):
        first = group.iloc[0]
        out.append(dict(
            id=case_id, calculator_name=calculator, gold=first.gold, prediction=pred,
            relative_error_pct=round(first.relative_error_pct, 3),
            cutpoint_sets=";".join(sorted(group.cutpoint_set.unique())),
            cutpoints_crossed=";".join(sorted(group.cutpoints.unique())),
            nearest_cutpoint=first.nearest_cutpoint,
            gold_distance_to_cutpoint=round(first.gold_distance_to_cutpoint, 4),
            rounding_only=bool(first.rounding_only),
            families=";".join(sorted(group.family.unique())),
            arms=";".join(sorted(group.arm.unique())),
            case_seed_rows=int(group.drop_duplicates(["family", "arm", "seed"]).shape[0]),
            changes_management="", decision_affected="", comment="",
        ))
    return pd.DataFrame(out).sort_values(["calculator_name", "id", "prediction"]).reset_index(drop=True)


def main() -> None:
    scored, summary = analyse()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_DIR / "correct_band_crossing_summary.csv", index=False, lineterminator="\n")
    crossing = scored[scored.crossing] if not scored.empty else scored
    crossing.to_csv(OUT_DIR / "correct_band_crossing_rows.csv", index=False, lineterminator="\n")
    review_sheet(scored).to_csv(OUT_DIR / "correct_band_crossing_review.csv", index=False, lineterminator="\n")
    pooled = summary[summary.calculator_name == "ALL decimal band calculators"]
    print(pooled[["cutpoint_set", "family", "arm", "correct_scorable_rows", "crossing_rows",
                  "crossing_pct", "rounding_only_rows"]].to_string(index=False))


if __name__ == "__main__":
    main()
