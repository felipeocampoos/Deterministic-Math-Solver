"""Correct-but-crossing analysis on synthetic rows (no result files needed)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import correct_band_crossing as cbc  # noqa: E402

AG, WELLS_PE = "Anion Gap", "Wells' Criteria for Pulmonary Embolism"
THRESHOLDS = {AG: [(8.0, True), (12.0, False)], WELLS_PE: [(2.0, True), (6.0, True)]}
REVIEW = pd.DataFrame([
    dict(calculator_name=AG, clinician_verdict="change", revised_cutpoints="12", revised_higher_at_equal="false",
         extra_variant_cutpoints="", extra_variant_higher_at_equal=""),
    dict(calculator_name=WELLS_PE, clinician_verdict="change", revised_cutpoints="4", revised_higher_at_equal="false",
         extra_variant_cutpoints="2;4;6", extra_variant_higher_at_equal="true;false;false"),
])


def frame(rows):
    cols = ["id", "seed", "is_correct", "calculator_name", "output_type", "parsed_prediction", "ground_truth_answer"]
    return pd.DataFrame(rows, columns=cols)


ROWS = frame([
    ("a", 42, True, AG, "decimal", 12.3, 11.8),    # correct, crosses 12 (gold normal, prediction high)
    ("b", 42, True, AG, "decimal", 10.2, 10.0),    # correct, same band
    ("c", 42, True, AG, "decimal", 12.0, 12.04),   # correct, 12 is in "normal" (12 not > 12); gold 12.04 is high
    ("d", 42, False, AG, "decimal", 20.0, 10.0),   # wrong: never counted here
    ("e", 42, True, AG, "decimal", 7.9, 8.1),      # crosses 8 (higher_at_equal true): 7.9 low, 8.1 normal
    ("f", 42, True, WELLS_PE, "integer", 3, 3),    # integer: cannot cross while correct
])


def run(rows=ROWS):
    loader = lambda family, arm: rows.copy()  # noqa: E731
    return cbc.analyse(loader=loader, families=[("fam", "Fam")], arms=[("A3", "Open-book arithmetic")],
                       thresholds=THRESHOLDS, review=REVIEW)


def test_crossing_rows_and_wrong_rows_excluded():
    scored, _ = run()
    prim = scored[scored.cutpoint_set == "primary"].set_index("id")
    assert set(prim.index) == {"a", "b", "c", "e"}
    assert prim.loc["a", "crossing"] and not prim.loc["b", "crossing"]
    assert prim.loc["c", "crossing"] and prim.loc["e", "crossing"]


def test_integer_calculator_cannot_cross():
    scored, summary = run()
    assert (scored.calculator_name != WELLS_PE).all()
    row = summary[(summary.cutpoint_set == "primary") & (summary.calculator_name == WELLS_PE)].iloc[0]
    assert not row.can_cross and row.crossing_rows == 0 and "integer" in row.note


def test_rounding_only_flag():
    scored, _ = run()
    prim = scored[scored.cutpoint_set == "primary"].set_index("id")
    assert prim.loc["c", "rounding_only"]          # 12.04 rounded to 0 decimals is 12
    assert not prim.loc["a", "rounding_only"]      # 11.8 rounded to 1 decimal is 11.8, not 12.3
    assert cbc.decimals_of(12.0) == 0 and cbc.decimals_of(179.7798654) == 7


def test_clinician_set_replaces_only_changed_calculators():
    sets = cbc.cutpoint_sets(THRESHOLDS, REVIEW)
    assert sets["clinician_decision"][AG] == [(12.0, False)]
    assert sets["primary"][AG] == THRESHOLDS[AG]
    assert sets["clinician_three_tier"][AG] == THRESHOLDS[AG]       # AG has no three-tier variant
    scored, _ = run()
    clin = scored[scored.cutpoint_set == "clinician_decision"].set_index("id")
    assert clin.loc["a", "crossing"] and not clin.loc["e", "crossing"]   # 8 is no longer a cut-point


def test_summary_matches_rows_and_review_covers_crossings():
    scored, summary = run()
    per_calc = summary[summary.calculator_name != "ALL decimal band calculators"]
    for set_name, group in per_calc.groupby("cutpoint_set"):
        assert group.crossing_rows.sum() == scored[(scored.cutpoint_set == set_name) & scored.crossing].shape[0]
    sheet = cbc.review_sheet(scored)
    crossed = scored[scored.crossing]
    assert set(zip(sheet.id, sheet.prediction)) == set(zip(crossed.id, crossed.prediction))
    assert {"changes_management", "decision_affected", "comment"} <= set(sheet.columns)
