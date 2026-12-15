"""Sensitivity of the reference-band crossing rate to the clinician-revised cut-points (#247).

    python analysis/reference_band_clinician.py [out.csv] [--root DIR]      (from gpt_and_med_lm_evaluation/)

`analysis/reference_band_clinician_review.csv` holds one clinician's verdict per calculator. For the calculators the
clinician changed (Anion Gap, Wells DVT, Wells PE) this re-evaluates `crosses_reference_band` with the revised cut-points
over the same wrong rows `error_severity.py` uses, and writes both counts side by side. The primary analysis
(`analysis/reference_band_thresholds.csv`, `reference_band_*.csv`) is not modified; this is a sensitivity table.

`--root` points at an `output/experiments` tree holding the `medcalc_bench_decomp_ladder_*` result folders (default: the
tree next to this repository's analysis folder).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import error_severity as es  # noqa: E402

REVIEW = es.EVAL_DIR / "analysis" / "reference_band_clinician_review.csv"
OUT = es.ROOT / "error_severity" / "reference_band_clinician_sensitivity.csv"
VERDICTS = {"keep", "change"}


def _cutpoints(points: str, equality: str) -> list[tuple[float, bool]]:
    values = [float(x) for x in str(points).split(";") if x.strip()]
    flags = [x.strip().lower() for x in str(equality).split(";") if x.strip()]
    if not values or len(values) != len(flags) or any(f not in {"true", "false"} for f in flags):
        raise ValueError(f"invalid cut-points {points!r} / {equality!r}")
    return sorted(zip(values, [f == "true" for f in flags]))


def parse_review(path: Path = REVIEW, thresholds_path: Path = es.THRESHOLDS) -> pd.DataFrame:
    """The review table, checked against the thresholds table (same calculators, valid verdicts and cut-points)."""
    review = pd.read_csv(path, dtype=str, keep_default_na=False)
    if review.calculator_name.duplicated().any():
        raise ValueError("duplicate calculators in the clinician review")
    thresholds = set(pd.read_csv(thresholds_path).calculator_name)
    if set(review.calculator_name) != thresholds:
        raise ValueError(f"review and thresholds differ: {sorted(set(review.calculator_name) ^ thresholds)}")
    bad = review[~review.clinician_verdict.isin(VERDICTS)]
    if not bad.empty:
        raise ValueError(f"clinician_verdict must be keep or change: {list(bad.calculator_name)}")
    for row in review.itertuples():
        if row.clinician_verdict == "change":
            _cutpoints(row.revised_cutpoints, row.revised_higher_at_equal)
            if row.extra_variant_cutpoints:
                _cutpoints(row.extra_variant_cutpoints, row.extra_variant_higher_at_equal)
        elif row.revised_cutpoints:
            raise ValueError(f"{row.calculator_name}: a kept calculator has revised cut-points")
    return review


def variants(review: pd.DataFrame) -> list[tuple[str, str, list[tuple[float, bool]]]]:
    """(calculator, variant name, cut-points) for every revised variant of a changed calculator."""
    out = []
    for row in review[review.clinician_verdict == "change"].itertuples():
        out.append((row.calculator_name, "decision_cutpoint", _cutpoints(row.revised_cutpoints, row.revised_higher_at_equal)))
        if row.extra_variant_cutpoints:
            out.append((row.calculator_name, "three_tier_plus_decision_cutpoint",
                        _cutpoints(row.extra_variant_cutpoints, row.extra_variant_higher_at_equal)))
    return out


def sensitivity(rows: pd.DataFrame, thresholds: dict, review: pd.DataFrame) -> pd.DataFrame:
    """Crossings under the current and the revised cut-points, per family, arm, calculator and variant."""
    out = []
    keys = ["family", "checkpoint", "arm", "arm_name"]
    for calculator, variant, revised in variants(review):
        sub = rows[(rows.calculator_name == calculator) & rows.reference_band_crossing.notna()]
        for key, group in sub.groupby(keys, sort=False):
            pred = group.parsed_prediction.map(es._number)
            gold = group.ground_truth_answer.map(es._number)
            now = [es.crosses_reference_band(p, g, thresholds[calculator]) for p, g in zip(pred, gold)]
            new = [es.crosses_reference_band(p, g, revised) for p, g in zip(pred, gold)]
            if [bool(x) for x in now] != [bool(x) for x in group.reference_band_crossing]:
                raise AssertionError(f"{calculator}: current-band crossings differ from error_severity")
            out.append(dict(
                **dict(zip(keys, key)), calculator_name=calculator, variant=variant,
                revised_cutpoints=";".join(f"{p:g}{'>=' if e else '>'}" for p, e in revised),
                scorable_rows=len(group),
                crossings_current=int(sum(now)), crossings_revised=int(sum(new)),
                crossing_pct_current=round(100 * sum(now) / len(group), 2),
                crossing_pct_revised=round(100 * sum(new) / len(group), 2),
                low_n=len(group) < es.LOW_N,
            ))
    return pd.DataFrame(out)


def main() -> None:
    args = sys.argv[1:]
    if "--root" in args:
        i = args.index("--root")
        es.ROOT = Path(args[i + 1])
        del args[i:i + 2]
    out = Path(args[0]) if args else OUT
    review = parse_review()
    table = sensitivity(es.analyse(), es.parse_thresholds(), review)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
