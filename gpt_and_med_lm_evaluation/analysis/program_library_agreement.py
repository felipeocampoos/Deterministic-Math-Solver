"""Replay Program-Solve against the validated calculator library.

For every E4 case covered by ``tool_calculators.py``, this analysis executes
the stored model-written program and the matching library function. The
library receives gold ``relevant_entities``; the stored program executes its
own case-specific literals, which were transcribed from a prompt containing
those entities. It reports correctness confusion categories and, separately,
whether the two computed outputs agree after display rounding.

A passing but numerically different output is an output-disagreement
candidate, not proof of "wrong logic": literals may have been transcribed or
rounded differently, and one input/output observation cannot establish
semantic program equivalence. Intermediate program behaviour is not recorded
by the sandbox, so semantic adjudication is explicitly outside this audit.

Zero model calls.  Run from ``gpt_and_med_lm_evaluation/``:

  python analysis/program_library_agreement.py [out_dir]
"""
from __future__ import annotations

import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ANALYSIS_DIR = Path(__file__).resolve().parent
_MODULE_DIR = _ANALYSIS_DIR.parent
for candidate in (_ANALYSIS_DIR, _MODULE_DIR):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from paper_paired_stats import covered_ids, result_files  # noqa: E402
from program_sandbox import STATUS_COMPUTED as PROGRAM_COMPUTED, run_program  # noqa: E402
from run_medcalc_bench_free_text import (  # noqa: E402
    parse_candidate_prediction,
    score_prediction,
)
from tool_calculators import (  # noqa: E402
    TOOL_STATUS_COMPUTED,
    compute_tool_answer,
    has_tool_calculator,
    variables_from_relevant_entities,
)

FAMILIES = ("qwen", "qwen32b", "mistral", "phi35")
EXPECTED_CASES = 440
EXPECTED_SEEDS = 5
NUMERIC_OUTPUT_TYPES = frozenset({"decimal", "integer", "numeric", "number"})
BOOTSTRAP_DRAWS = 10_000

INPUT_COLUMNS = [
    "id",
    "seed",
    "calculator_name",
    "output_type",
    "relevant_entities",
    "formulate_expression_json",
    "ground_truth_answer",
    "lower_limit",
    "upper_limit",
]


def _source(raw: Any) -> str:
    """Decode the JSON string stored by Program-Solve."""
    if not isinstance(raw, str) or not raw:
        return ""
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        return ""
    return decoded if isinstance(decoded, str) else ""


def score_answer(answer: str, row: pd.Series) -> tuple[bool, str]:
    result = score_prediction(
        raw_prediction=f"Final answer: {answer}",
        output_type=str(row["output_type"]),
        ground_truth_answer=str(row["ground_truth_answer"]),
        lower_limit=row["lower_limit"],
        upper_limit=row["upper_limit"],
    )
    return bool(result.is_correct), result.normalized_prediction


def outputs_agree(
    output_type: str,
    program_answer: str,
    library_answer: str,
    *,
    display_digits: int = 4,
) -> bool:
    """Compare values after accounting for both outputs' display precision.

    Numeric agreement permits at most half a unit in the coarser output's last
    displayed decimal place. This treats ``338`` versus ``338.4`` as ordinary
    whole-number rounding, but not ``338`` versus ``338.6``. Dates and
    structured text use canonical exact match.
    """
    normalized_type = str(output_type).strip().lower()
    if normalized_type in NUMERIC_OUTPUT_TYPES:
        try:
            left, right = Decimal(str(program_answer)), Decimal(str(library_answer))
        except (InvalidOperation, ValueError):
            return False
        difference = abs(left - right)
        program_digits = max(0, -left.as_tuple().exponent)
        coarser_digits = min(program_digits, display_digits)
        rounding_tolerance = Decimal("0.5") * (Decimal(10) ** -coarser_digits)
        return difference <= rounding_tolerance + Decimal("1e-12")

    left = parse_candidate_prediction(f"Final answer: {program_answer}", output_type)
    right = parse_candidate_prediction(f"Final answer: {library_answer}", output_type)
    return bool(left.normalized_prediction) and left.normalized_prediction == right.normalized_prediction


def library_display_digits(calculator_name: str) -> int:
    """Decimal precision used by the matching ``tool_calculators`` function."""
    name = calculator_name.lower()
    if name.startswith("qtc "):
        return 1
    if (
        "body surface area" in name
        or "delta ratio" in name
        or "fractional excretion of sodium" in name
    ):
        return 3
    return 2


def classify(
    *,
    program_has_value: bool,
    program_correct: bool,
    library_correct: bool,
) -> str:
    """Correctness confusion category requested by issue #166.

    "Agree" refers to the two correctness verdicts; value-level agreement is
    retained as a separate column so a jointly passing but numerically
    different output is not hidden.
    """
    if not program_has_value:
        return "program-no-value"
    if program_correct and library_correct:
        return "agree-correct"
    if not program_correct and not library_correct:
        return "agree-wrong"
    if program_correct:
        return "disagree-program-correct"
    return "disagree-library-correct"


def load_family(family: str) -> pd.DataFrame:
    root = Path("output/experiments") / f"medcalc_bench_decomp_ladder_{family}"
    paths = result_files(root, "E4", "all")
    if not paths:
        raise ValueError(f"no E4 results found for {family}")
    frames = [pd.read_csv(path, usecols=INPUT_COLUMNS) for path in paths]
    frame = pd.concat(frames, ignore_index=True).drop_duplicates(["seed", "id"], keep="last")
    frame = frame[frame["id"].isin(covered_ids())].copy()
    if frame["id"].nunique() != EXPECTED_CASES or frame["seed"].nunique() != EXPECTED_SEEDS:
        raise ValueError(
            f"{family}: expected {EXPECTED_CASES} cases x {EXPECTED_SEEDS} seeds, "
            f"found {frame['id'].nunique()} x {frame['seed'].nunique()}"
        )
    unsupported = sorted(set(frame.loc[~frame["calculator_name"].map(has_tool_calculator), "calculator_name"]))
    if unsupported:
        raise ValueError(f"{family}: covered ids include unsupported calculators: {unsupported}")
    return frame.sort_values(["seed", "id"]).reset_index(drop=True)


def replay_row(family: str, row: pd.Series) -> dict[str, Any]:
    program = run_program(_source(row["formulate_expression_json"]))
    program_has_value = program.status == PROGRAM_COMPUTED
    program_correct, program_normalized = (
        score_answer(program.answer, row) if program_has_value else (False, "")
    )

    library_error = ""
    library_answer = ""
    library_rationale = ""
    library_variables: dict[str, Any] = {}
    library_status = "error"
    try:
        variables = variables_from_relevant_entities(str(row["relevant_entities"]))
        library = compute_tool_answer(str(row["calculator_name"]), {"variables": variables})
        library_status = library.status
        library_answer = library.answer
        library_rationale = library.rationale
        library_variables = library.variables_used
    except (ArithmeticError, ValueError, TypeError, KeyError, SyntaxError) as exc:
        library_error = str(exc)

    library_has_value = library_status == TOOL_STATUS_COMPUTED
    library_correct, library_normalized = (
        score_answer(library_answer, row) if library_has_value else (False, "")
    )
    value_agreement = (
        program_has_value
        and library_has_value
        and outputs_agree(
            str(row["output_type"]),
            program.answer,
            library_answer,
            display_digits=library_display_digits(str(row["calculator_name"])),
        )
    )
    pass_but_different = program_correct and library_correct and not value_agreement
    relative_difference_pct = float("nan")
    if (
        program_has_value
        and library_has_value
        and str(row["output_type"]).strip().lower() in NUMERIC_OUTPUT_TYPES
    ):
        try:
            program_number = Decimal(str(program.answer))
            library_number = Decimal(str(library_answer))
            if library_number:
                relative_difference_pct = float(
                    abs(program_number - library_number) / abs(library_number) * 100
                )
        except InvalidOperation:
            pass

    return {
        "family": family,
        "id": row["id"],
        "seed": int(row["seed"]),
        "calculator_name": row["calculator_name"],
        "output_type": row["output_type"],
        "program_status": program.status,
        "program_error": program.error,
        "program_answer": program.answer,
        "program_normalized_answer": program_normalized,
        "program_correct": program_correct,
        "library_status": library_status,
        "library_error": library_error,
        "library_answer": library_answer,
        "library_normalized_answer": library_normalized,
        "library_correct": library_correct,
        "output_agreement": value_agreement,
        "category": classify(
            program_has_value=program_has_value,
            program_correct=program_correct,
            library_correct=library_correct,
        ),
        "pass_but_numerically_different": pass_but_different,
        "relative_difference_pct": relative_difference_pct,
        "semantic_status": (
            "output_difference_candidate"
            if pass_but_different
            else "indeterminate_from_single_input"
        ),
        "library_rationale": library_rationale,
        "library_variables_used": json.dumps(library_variables, sort_keys=True),
        "program_normalization": program.normalized,
    }


def replay_all() -> pd.DataFrame:
    rows = []
    for family in FAMILIES:
        frame = load_family(family)
        for _, row in frame.iterrows():
            rows.append(replay_row(family, row))
        print(f"{family}: replayed {len(frame)} case-seed rows")
    return pd.DataFrame(rows)


def case_cluster_ratio_ci(
    frame: pd.DataFrame,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = 166,
) -> tuple[float, float]:
    """Bootstrap cases while retaining every seed and family of each case."""
    per_case = (
        frame.groupby("id", sort=True)
        .agg(
            numerator=("pass_but_numerically_different", "sum"),
            denominator=("program_correct", "sum"),
        )
        .reset_index(drop=True)
    )
    numerator = per_case["numerator"].to_numpy(dtype=float)
    denominator = per_case["denominator"].to_numpy(dtype=float)
    if not len(per_case) or denominator.sum() == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(per_case), size=(draws, len(per_case)))
    sampled_denominator = denominator[indices].sum(axis=1)
    valid = sampled_denominator > 0
    ratios = 100 * numerator[indices].sum(axis=1)[valid] / sampled_denominator[valid]
    low, high = np.percentile(ratios, [2.5, 97.5])
    return round(float(low), 2), round(float(high), 2)


def checkpoint_summary(per_case: pd.DataFrame) -> pd.DataFrame:
    categories = [
        "agree-correct",
        "agree-wrong",
        "disagree-program-correct",
        "disagree-library-correct",
        "program-no-value",
    ]
    rows = []
    for family, frame in per_case.groupby("family", sort=False):
        counts = frame["category"].value_counts()
        passing = frame["program_correct"]
        different = frame["pass_but_numerically_different"]
        magnitudes = frame.loc[different, "relative_difference_pct"].dropna()
        low, high = case_cluster_ratio_ci(frame)
        row = {
            "family": family,
            "n_cases": int(frame["id"].nunique()),
            "n_seeds": int(frame["seed"].nunique()),
            "n_case_seed": len(frame),
            **{category: int(counts.get(category, 0)) for category in categories},
            "program_accuracy_pct": round(100 * float(passing.mean()), 2),
            "library_accuracy_pct": round(100 * float(frame["library_correct"].mean()), 2),
            "output_agreement_pct": round(100 * float(frame["output_agreement"].mean()), 2),
            "pass_but_numerically_different_n": int(different.sum()),
            "different_unique_cases": int(frame.loc[different, "id"].nunique()),
            "different_calculators": int(frame.loc[different, "calculator_name"].nunique()),
            "different_pct_of_all": round(100 * float(different.mean()), 2),
            "different_pct_of_program_passes": round(
                100 * float(different.sum()) / int(passing.sum()), 2
            )
            if passing.any()
            else 0.0,
            "case_cluster_bootstrap95_low": low,
            "case_cluster_bootstrap95_high": high,
            "difference_median_pct": round(float(magnitudes.median()), 3)
            if len(magnitudes)
            else float("nan"),
            "difference_max_pct": round(float(magnitudes.max()), 3)
            if len(magnitudes)
            else float("nan"),
            "difference_under_1pct_n": int((magnitudes < 1).sum()),
        }
        if sum(row[category] for category in categories) != len(frame):
            raise AssertionError(f"{family}: categories are not exhaustive")
        rows.append(row)
    return pd.DataFrame(rows)


def calculator_summary(per_case: pd.DataFrame) -> pd.DataFrame:
    return (
        per_case.groupby(["family", "calculator_name"], as_index=False)
        .agg(
            n=("id", "size"),
            program_accuracy_pct=("program_correct", lambda s: round(100 * float(s.mean()), 2)),
            library_accuracy_pct=("library_correct", lambda s: round(100 * float(s.mean()), 2)),
            output_agreement_pct=("output_agreement", lambda s: round(100 * float(s.mean()), 2)),
            pass_but_numerically_different_n=("pass_but_numerically_different", "sum"),
        )
        .sort_values(
            ["family", "pass_but_numerically_different_n"],
            ascending=[True, False],
        )
    )


def overall_summary(per_case: pd.DataFrame) -> pd.DataFrame:
    passing = per_case["program_correct"].astype(bool)
    different = per_case["pass_but_numerically_different"].astype(bool)
    magnitudes = per_case.loc[different, "relative_difference_pct"].dropna()
    low, high = case_cluster_ratio_ci(per_case)
    return pd.DataFrame(
        [
            {
                "n_case_seed": len(per_case),
                "n_unique_cases": int(per_case["id"].nunique()),
                "n_families": int(per_case["family"].nunique()),
                "program_passes": int(passing.sum()),
                "pass_but_numerically_different_n": int(different.sum()),
                "different_unique_cases": int(per_case.loc[different, "id"].nunique()),
                "different_calculators": int(
                    per_case.loc[different, "calculator_name"].nunique()
                ),
                "different_pct_of_program_passes": round(
                    100 * float(different.sum()) / int(passing.sum()), 2
                ),
                "different_pct_of_all": round(100 * float(different.mean()), 2),
                "case_cluster_bootstrap95_low": low,
                "case_cluster_bootstrap95_high": high,
                "difference_median_pct": round(float(magnitudes.median()), 3),
                "difference_max_pct": round(float(magnitudes.max()), 3),
                "difference_under_1pct_n": int((magnitudes < 1).sum()),
                "difference_under_1pct_pct": round(
                    100 * float((magnitudes < 1).mean()), 2
                ),
            }
        ]
    )


def interpretation(summary: pd.DataFrame, per_case: pd.DataFrame) -> str:
    pooled = overall_summary(per_case).iloc[0]
    lines = [
        "# Program-vs-library output agreement on covered cases",
        "",
        "Each stored Program-Solve program was re-executed with its own embedded case-specific "
        "literals. The validated library was separately run on gold `relevant_entities`. Because "
        "the sandboxed programs do not accept an input bag, this is not a same-input semantic "
        "equivalence test: it includes literal transcription as well as formula execution.",
        "",
        "The five confusion categories compare benchmark correctness verdicts. Output agreement "
        "is a separate check within the coarser answer's displayed rounding precision "
        "(canonical exact match for nonnumeric outputs). The validated library is correct on "
        "every row; consequently `agree-wrong` and `disagree-program-correct` are zero.",
        "",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"- **{row.family}:** Program-Solve {row.program_accuracy_pct:.2f}% correct; "
            f"library {row.library_accuracy_pct:.2f}%; {row.output_agreement_pct:.2f}% output "
            f"agreement. {row.pass_but_numerically_different_n} passing rows "
            f"({row.different_pct_of_program_passes:.2f}% of Program-Solve passes; "
            f"case-clustered 95% CI {row.case_cluster_bootstrap95_low:.2f}–"
            f"{row.case_cluster_bootstrap95_high:.2f}%) were numerically different."
        )
    lines.extend(
        [
            "",
            "## Clinical-validity interpretation",
            "",
            "Final-answer accuracy alone is insufficient evidence of correct clinical reasoning. "
            f"Across checkpoints, {int(pooled.pass_but_numerically_different_n)}/"
            f"{int(pooled.program_passes)} passing rows ({pooled.different_pct_of_program_passes:.2f}%; "
            f"case-clustered 95% CI {pooled.case_cluster_bootstrap95_low:.2f}–"
            f"{pooled.case_cluster_bootstrap95_high:.2f}%) were numerically different from the "
            f"library. They represent {int(pooled.different_unique_cases)} unique cases across "
            f"{int(pooled.different_calculators)} calculators; {int(pooled.difference_under_1pct_n)} "
            f"({pooled.difference_under_1pct_pct:.1f}%) differ by under 1% (median "
            f"{pooled.difference_median_pct:.3f}%, maximum {pooled.difference_max_pct:.3f}%). "
            "These are candidates for semantic review, not demonstrated wrong-reason cases. "
            "The current sandbox exposes only a final value, so intermediate-behaviour comparison "
            "is deferred; establishing logic divergence requires counterfactual parameterized "
            "execution or blinded source annotation.",
            "",
        ]
    )
    return "\n".join(lines)


def main(out_dir: str = "output/experiments/program_library_agreement") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_case = replay_all()
    summary = checkpoint_summary(per_case)
    by_calculator = calculator_summary(per_case)
    pooled = overall_summary(per_case)
    per_case.to_csv(out / "per_case.csv", index=False)
    summary.to_csv(out / "checkpoint_summary.csv", index=False)
    by_calculator.to_csv(out / "calculator_summary.csv", index=False)
    pooled.to_csv(out / "overall_summary.csv", index=False)
    (out / "interpretation.md").write_text(interpretation(summary, per_case))
    print(summary.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "output/experiments/program_library_agreement")
