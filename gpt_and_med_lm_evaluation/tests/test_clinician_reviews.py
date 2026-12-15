"""Tests for analysis/clinician_reviews.py (returned manual reviews: #151, #167/#247, #176, correct-but-crossing)."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

EVAL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL_DIR / "analysis"))
import clinician_reviews as cr  # noqa: E402
import reference_band_clinician as rbc  # noqa: E402


def test_cohen_kappa_hand_example():
    # 10 items, 8 agree; marginals a: 6 yes / 4 no, b: 4 yes / 6 no -> pe = 0.48, kappa = (0.8-0.48)/0.52
    a = ["y"] * 6 + ["n"] * 4
    b = ["y"] * 4 + ["n"] * 2 + ["n"] * 4
    assert cr.cohen_kappa(a, b) == pytest.approx((0.8 - 0.48) / 0.52)
    assert cr.cohen_kappa(["y", "n"], ["y", "n"]) == pytest.approx(1.0)
    assert math.isnan(cr.cohen_kappa(["y", "y"], ["y", "y"]))


def test_fleiss_kappa_hand_example():
    # perfect agreement on mixed labels -> 1; one rater off on one of four items -> hand value
    assert cr.fleiss_kappa([["a"] * 3, ["b"] * 3, ["a"] * 3, ["b"] * 3]) == pytest.approx(1.0)
    ratings = [["a", "a", "a"], ["b", "b", "b"], ["a", "a", "b"], ["b", "b", "b"]]
    p_bar = (1 + 1 + 1 / 3 + 1) / 4
    pe = (5 / 12) ** 2 + (7 / 12) ** 2
    assert cr.fleiss_kappa(ratings) == pytest.approx((p_bar - pe) / (1 - pe))


def test_angelo_review_unchanged_and_still_valid():
    # The primary sensitivity input must stay as committed in #247 (Angelo only) and keep passing its own checks.
    committed = subprocess.run(["git", "show", "0fc45564:gpt_and_med_lm_evaluation/analysis/reference_band_clinician_review.csv"],
                               cwd=EVAL_DIR, capture_output=True, check=False)
    if committed.returncode != 0:
        pytest.skip("git history not available")
    assert cr.REVIEWS["Angelo"].read_bytes() == committed.stdout
    rbc.parse_review(cr.REVIEWS["Angelo"])


def test_reviewer_tables_cover_the_same_calculators():
    names = [set(pd.read_csv(p, dtype=str).calculator_name) for p in cr.REVIEWS.values()]
    assert names[0] == names[1] == names[2] and len(names[0]) == 17


def test_family_verdicts_and_agreement():
    verdicts = cr.family_verdicts()
    assert len(verdicts) == 13
    by = verdicts.set_index("family")
    assert set(by.index[by.unanimous & (by.majority == "change")]) == {"Anion gap", "Wells DVT"}
    assert by.loc["Wells PE", "majority"] == "change" and by.loc["FIB-4", "majority"] == "keep"
    assert by.loc["HAS-BLED", "Tjasa"] == ""          # left blank in the #247 comment
    agree = cr.agreement(verdicts).set_index("comparison")
    assert agree.loc["Angelo vs Tjasa", ["families", "agree"]].tolist() == [12, 11]
    assert agree.loc["Angelo vs Feras", ["families", "agree"]].tolist() == [13, 12]
    assert agree.loc["all three", "statistic"] == "Fleiss"


def test_rater2_feras_rows():
    frame = cr.rater2_feras()
    assert len(frame) == 27 and list(frame["#"])[:2] == ["B01", "B02"]


def test_crossing_adjudicated_matches_merged_sheet():
    frame, summary = cr.crossing_adjudicated()
    assert summary["items"] == 6 and summary["case_seed_rows"] == 17
    assert summary["readers_agree"] == 5 and summary["kappa"] == pytest.approx(0.571, abs=1e-3)
    assert summary["final_changes_items"] == 2 and summary["final_changes_case_seed_rows"] == 8
    assert summary["arms"] == "A3"
    assert list(frame.loc[frame.adjudicated_by != "", "Item"]) == ["X1"]


def test_failure_extra_reader_joins_every_item():
    frame = cr.failure_extra_reader()
    assert len(frame) == 9 and frame.case_key.nunique() == 7
    assert frame.loc[frame.item == "R01", "feras_flag"].item() == ""
    assert int(frame.underspecified_agrees_final.sum()) == 8      # R02 is the one Feras also calls underspecified


def test_riskcalcs_audit_rows():
    frame, summary = cr.riskcalcs_audit()
    assert len(frame) == 30
    repro = summary[summary.field == "reproduces_example"].set_index("value")["count"]
    assert repro.to_dict() == {"yes": 22, "no": 7, "cannot_check": 1}
