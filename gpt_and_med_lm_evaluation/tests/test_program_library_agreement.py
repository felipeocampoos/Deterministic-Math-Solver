"""Unit tests for the zero-call Program-vs-library replay analysis."""
from pathlib import Path
import sys

import pandas as pd

MODULE_DIR = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = MODULE_DIR / "analysis"
for candidate in (MODULE_DIR, ANALYSIS_DIR):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import program_library_agreement as agreement  # noqa: E402
from program_library_agreement import (  # noqa: E402
    case_cluster_ratio_ci,
    checkpoint_summary,
    classify,
    library_display_digits,
    overall_summary,
    outputs_agree,
)
from program_sandbox import ProgramResult  # noqa: E402
from tool_calculators import ToolComputation  # noqa: E402


def test_outputs_agree_ignores_small_numeric_formatting_difference():
    assert outputs_agree("decimal", "457.6666667", "457.7", display_digits=1)
    assert outputs_agree("decimal", "0.5142857143", "0.51", display_digits=2)
    assert outputs_agree("decimal", "338", "338.4", display_digits=1)
    assert not outputs_agree("decimal", "338", "338.6", display_digits=1)


def test_outputs_agree_rejects_benchmark_pass_band_difference():
    # Both can pass a +/-5% benchmark interval, but they are not the same
    # displayed result after accounting for two-decimal rounding.
    assert not outputs_agree("decimal", "104.9", "100", display_digits=2)


def test_outputs_agree_canonicalizes_dates():
    assert outputs_agree("date", "January 26, 2006", "01/26/2006")


def test_library_display_digits_matches_calculator_implementations():
    assert library_display_digits("QTc Bazett Calculator") == 1
    assert library_display_digits("Fractional Excretion of Sodium (FENa)") == 3
    assert library_display_digits("Delta Gap") == 2
    assert library_display_digits("Albumin Corrected Delta Gap") == 2
    assert library_display_digits("Delta Ratio") == 3
    assert library_display_digits("Body Mass Index (BMI)") == 2


def test_classification_is_exhaustive():
    assert classify(program_has_value=False, program_correct=False, library_correct=True) == "program-no-value"
    assert classify(program_has_value=True, program_correct=True, library_correct=True) == "agree-correct"
    assert classify(program_has_value=True, program_correct=False, library_correct=False) == "agree-wrong"
    assert (
        classify(program_has_value=True, program_correct=True, library_correct=False)
        == "disagree-program-correct"
    )
    assert (
        classify(program_has_value=True, program_correct=False, library_correct=True)
        == "disagree-library-correct"
    )


def test_summary_separates_correctness_from_output_agreement():
    frame = pd.DataFrame(
        [
            {
                "family": "test",
                "id": 1,
                "seed": 42,
                "category": "agree-correct",
                "program_correct": True,
                "library_correct": True,
                "output_agreement": True,
                "pass_but_numerically_different": False,
                "relative_difference_pct": 0.0,
                "calculator_name": "A",
            },
            {
                "family": "test",
                "id": 2,
                "seed": 42,
                "category": "agree-correct",
                "program_correct": True,
                "library_correct": True,
                "output_agreement": False,
                "pass_but_numerically_different": True,
                "relative_difference_pct": 2.0,
                "calculator_name": "A",
            },
            {
                "family": "test",
                "id": 3,
                "seed": 42,
                "category": "program-no-value",
                "program_correct": False,
                "library_correct": True,
                "output_agreement": False,
                "pass_but_numerically_different": False,
                "relative_difference_pct": float("nan"),
                "calculator_name": "B",
            },
        ]
    )
    row = checkpoint_summary(frame).iloc[0]
    assert row["agree-correct"] == 2
    assert row["program-no-value"] == 1
    assert row["output_agreement_pct"] == 33.33
    assert row["different_pct_of_program_passes"] == 50.0
    assert row["different_unique_cases"] == 1


def test_case_cluster_ci_and_overall_summary_keep_repeated_seeds_together():
    frame = pd.DataFrame(
        {
            "family": ["a"] * 4,
            "id": [1, 1, 2, 2],
            "seed": [42, 43, 42, 43],
            "calculator_name": ["A"] * 4,
            "program_correct": [True] * 4,
            "pass_but_numerically_different": [True, True, False, False],
            "relative_difference_pct": [2.0, 2.0, float("nan"), float("nan")],
        }
    )
    low, high = case_cluster_ratio_ci(frame, draws=500, seed=1)
    assert low == 0.0
    assert high == 100.0
    row = overall_summary(frame).iloc[0]
    assert row["different_unique_cases"] == 1
    assert row["different_pct_of_program_passes"] == 50.0


def _replay_row() -> pd.Series:
    return pd.Series(
        {
            "id": "case-1",
            "seed": 42,
            "calculator_name": "Body Mass Index (BMI)",
            "output_type": "decimal",
            "relevant_entities": "{'weight': [50, 'kg'], 'height': [158.1, 'cm']}",
            "formulate_expression_json": '"def solve():\\n    return 20"',
            "ground_truth_answer": "20",
            "lower_limit": "19",
            "upper_limit": "21",
        }
    )


def test_replay_row_executes_program_and_library(monkeypatch):
    monkeypatch.setattr(
        agreement,
        "run_program",
        lambda _source: ProgramResult(status="computed", answer="20"),
    )
    monkeypatch.setattr(
        agreement,
        "compute_tool_answer",
        lambda _name, _analysis: ToolComputation("20", "computed", "reference", {"x": 1}),
    )
    result = agreement.replay_row("test", _replay_row())
    assert result["category"] == "agree-correct"
    assert result["output_agreement"] is True
    assert result["pass_but_numerically_different"] is False


def test_replay_row_records_library_arithmetic_error(monkeypatch):
    monkeypatch.setattr(
        agreement,
        "run_program",
        lambda _source: ProgramResult(status="computed", answer="20"),
    )

    def fail(_name, _analysis):
        raise ZeroDivisionError("division by zero")

    monkeypatch.setattr(agreement, "compute_tool_answer", fail)
    result = agreement.replay_row("test", _replay_row())
    assert result["library_status"] == "error"
    assert result["library_error"] == "division by zero"
    assert result["category"] == "disagree-program-correct"
