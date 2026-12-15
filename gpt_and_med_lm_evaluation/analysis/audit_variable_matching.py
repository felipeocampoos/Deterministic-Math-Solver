"""Audit VariableBag name resolution over the 440-case tool-supported subset (#49).

For each of the 22 deterministic tool calculators, over its 20 real cases:
  1. Resolution rate: does compute_tool_answer() succeed end to end?
  2. Collision audit: for every target-name tuple a calculator actually
     queries (e.g. _anion_gap queries ("sodium", "na")), replay
     VariableBag's own bidirectional-substring/first-match-wins rule against
     that row's real entity names and log which entity matched, and whether
     more than one entity would have matched -- a collision that would
     silently bind the wrong value without ever showing up as a
     missing-variable error.

QUERY_LOG below is a hand-transcribed mirror of every vars.number()/.text()/
.flag() call in tool_calculators.py. It is read-only tooling, not part of the
calculators themselves; keep it in sync if a calculator's query names change.

Read-only: does not modify VariableBag's matching semantics (published
medcalc_bodhi_tool_verified numbers depend on them) -- ambiguities found here
should be fixed by adding aliases to a calculator's own query names, never by
loosening/tightening VariableBag itself.

Usage: python analysis/audit_variable_matching.py \
    [--dataset datasets/generated/medcalc_bench/test_all.csv] [--output <out.csv>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calculator_formulas import canonical_formula_name, normalize_calculator_name
from run_medcalc_bench_free_text import score_prediction
from tool_calculators import (
    SPECIAL_CALCULATOR_NAMES,
    TOOL_CALCULATORS,
    compute_tool_answer,
    variables_from_relevant_entities,
)

DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "datasets" / "generated" / "medcalc_bench" / "test_all.csv"

_SEX = ("sex", "female", "sex female", "gender")
_LMP = ("last menstrual date", "last menstrual period", "lmp")

QUERY_LOG: dict[str, list[tuple[str, ...]]] = {
    "Body Mass Index (BMI)": [("weight kg", "weight"), ("height cm", "height")],
    "Body Surface Area": [("height cm", "height"), ("weight kg", "weight")],
    "Mean Arterial Pressure (MAP)": [
        ("systolic blood pressure", "systolic bp", "sbp"),
        ("diastolic blood pressure", "diastolic bp", "dbp"),
    ],
    "Anion Gap": [("sodium", "na"), ("chloride", "cl"), ("bicarbonate", "hco3", "co2")],
    "Corrected Calcium": [("calcium", "measured calcium"), ("albumin",)],
    "Sodium Correction for Hyperglycemia": [("sodium", "na"), ("glucose",)],
    "Osmolal Gap": [("sodium", "na"), ("glucose",), ("bun", "blood urea nitrogen")],
    # _fena tries number_exact() first (order-independent) and falls back to
    # the fuzzy names below only if no exact match exists.
    "Fractional Excretion of Sodium (FENa)": [
        ("urine sodium", "urine na"),
        ("plasma creatinine", "serum creatinine"),
        ("plasma sodium", "serum sodium"),
        ("urine creatinine",),
    ],
    "QTc Bazett Calculator": [("qt", "qt interval"), ("rr interval",), ("heart rate", "hr")],
    "QTc Fridericia Calculator": [("qt", "qt interval"), ("rr interval",), ("heart rate", "hr")],
    "QTc Framingham Calculator": [("qt", "qt interval"), ("rr interval",), ("heart rate", "hr")],
    "QTc Hodges Calculator": [("qt", "qt interval"), ("rr interval",), ("heart rate", "hr")],
    "Creatinine Clearance (Cockcroft-Gault)": [
        ("age",), ("weight kg", "weight"), ("height cm", "height"), ("serum creatinine", "creatinine"), _SEX,
    ],
    "Free Water Deficit": [
        ("weight kg", "weight"), ("sodium", "serum sodium", "na"), ("age",), _SEX,
    ],
    # SPECIAL_CALCULATOR_NAMES keys (normalized, lowercased) -- delta gap/
    # ratio compute anion gap from raw labs (never a precomputed "anion gap"
    # entity in real data); both albumin-corrected variants add albumin.
    "albumin corrected anion gap": [
        ("sodium", "na"), ("chloride", "cl"), ("bicarbonate", "hco3", "co2"), ("albumin",),
    ],
    "delta gap": [("sodium", "na"), ("chloride", "cl"), ("bicarbonate", "hco3", "co2")],
    "albumin corrected delta gap": [
        ("sodium", "na"), ("chloride", "cl"), ("bicarbonate", "hco3", "co2"), ("albumin",),
    ],
    "delta ratio": [("sodium", "na"), ("chloride", "cl"), ("bicarbonate", "hco3", "co2")],
    "albumin corrected delta ratio": [
        ("sodium", "na"), ("chloride", "cl"), ("bicarbonate", "hco3", "co2"), ("albumin",),
    ],
    # "last menstrual date" is tried before the bare "date" fallback so this
    # never collides with "Current Date" in the same row.
    "estimated date of conception": [_LMP],
    "estimated due date": [_LMP, ("cycle length",)],
    "estimated gestational age": [_LMP, ("current date", "today's date", "today")],
}


def _resolves(calculator_name: str) -> bool:
    canonical = canonical_formula_name(calculator_name)
    normalized = normalize_calculator_name(calculator_name)
    return canonical in TOOL_CALCULATORS or normalized in SPECIAL_CALCULATOR_NAMES


def _query_log_for(calculator_name: str) -> list[tuple[str, ...]]:
    if calculator_name in QUERY_LOG:
        return QUERY_LOG[calculator_name]
    normalized = normalize_calculator_name(calculator_name)
    return QUERY_LOG.get(normalized, [])


def audit_row_collisions(calculator_name: str, case_id, variables: list[dict]) -> list[dict]:
    """Replay VariableBag's own matching rule for each name this calculator
    queries against this row's real entities; flag every ambiguous bind."""
    normalized_entities = [
        (normalize_calculator_name(v.get("name", "")), v.get("name", "")) for v in variables
    ]
    rows = []
    for names in _query_log_for(calculator_name):
        matched_entity = None
        for target_raw in names:
            target = normalize_calculator_name(target_raw)
            candidates = [
                raw for norm, raw in normalized_entities
                if target and (target in norm or norm in target)
            ]
            if candidates:
                matched_entity = candidates[0]
                rows.append({
                    "calculator_name": calculator_name,
                    "case_id": case_id,
                    "queried_names": " | ".join(names),
                    "matched_on": target_raw,
                    "matched_entity": matched_entity,
                    "n_candidate_matches": len(candidates),
                    "all_candidates": "; ".join(candidates),
                    "ambiguous": len(candidates) > 1,
                })
                break
        if matched_entity is None:
            rows.append({
                "calculator_name": calculator_name,
                "case_id": case_id,
                "queried_names": " | ".join(names),
                "matched_on": None,
                "matched_entity": None,
                "n_candidate_matches": 0,
                "all_candidates": "",
                "ambiguous": False,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.dataset)
    tool_rows = df[df["calculator_name"].apply(_resolves)]

    per_calc_rows = []
    all_match_rows = []
    for calc_name, group in tool_rows.groupby("calculator_name"):
        n_total = len(group)
        n_resolved = 0
        n_correct = 0
        missing_reasons: list[str] = []
        wrong_examples: list[str] = []
        for _, row in group.iterrows():
            variables: list[dict[str, Any]] = []
            try:
                variables = variables_from_relevant_entities(row["relevant_entities"])
                result = compute_tool_answer(calc_name, {"variables": variables})
                n_resolved += 1
            except (ValueError, TypeError, SyntaxError, AttributeError, ZeroDivisionError) as exc:
                missing_reasons.append(str(exc))
                all_match_rows.extend(
                    audit_row_collisions(
                        calc_name,
                        row.get("id", ""),
                        variables,
                    )
                )
                continue
            score = score_prediction(
                raw_prediction=result.answer,
                output_type=row["output_type"],
                ground_truth_answer=str(row["ground_truth_answer"]),
                lower_limit=str(row.get("lower_limit", "")),
                upper_limit=str(row.get("upper_limit", "")),
            )
            if score.is_correct:
                n_correct += 1
            else:
                wrong_examples.append(f"{row.get('id', '')}: got {result.answer} gt {row['ground_truth_answer']}")
            all_match_rows.extend(audit_row_collisions(calc_name, row.get("id", ""), variables))

        per_calc_rows.append({
            "calculator_name": calc_name,
            "n_cases": n_total,
            "n_resolved": n_resolved,
            "n_correct": n_correct,
            "accuracy": round(n_correct / n_total, 4) if n_total else 0.0,
            "sample_missing_reasons": " | ".join(sorted(set(missing_reasons))[:2]),
            "sample_wrong": " | ".join(wrong_examples[:2]),
        })

    per_calc_df = pd.DataFrame(per_calc_rows).sort_values("accuracy")
    match_df = pd.DataFrame(all_match_rows)
    collisions_df = match_df[match_df["ambiguous"]].drop_duplicates(
        subset=["calculator_name", "queried_names", "matched_entity", "all_candidates"]
    ) if not match_df.empty else match_df
    unresolved_df = match_df[match_df["matched_entity"].isna()].drop_duplicates(
        subset=["calculator_name", "queried_names"]
    ) if not match_df.empty else match_df

    print(f"Tool-supported subset: {len(tool_rows)} cases across {len(per_calc_rows)} calculators")
    print(per_calc_df[["calculator_name", "n_cases", "n_resolved", "n_correct", "accuracy"]].to_string(index=False))
    for _, r in per_calc_df.iterrows():
        if r["accuracy"] < 1.0:
            print(f"  {r['calculator_name']}: {r['sample_missing_reasons']} {r['sample_wrong']}")
    overall_accuracy = per_calc_df["n_correct"].sum() / per_calc_df["n_cases"].sum()
    gate_status = "PASS" if overall_accuracy >= 0.97 else "FAIL"
    print(f"\nA4 gold-solver accuracy: {overall_accuracy:.4f} ({per_calc_df['n_correct'].sum()}/{per_calc_df['n_cases'].sum()}) -- #48 gate (>=97%): {gate_status}")

    if not collisions_df.empty:
        print(f"\n{len(collisions_df)} ambiguous name-collision pattern(s) under fuzzy substring matching alone (more than one entity would match the same query):")
        print(collisions_df[["calculator_name", "queried_names", "matched_entity", "all_candidates"]].to_string(index=False))
        print(
            "NOTE: the FENa collisions above ('urine sodium'/'urine na' and 'urine creatinine' vs. "
            "'creatinine'/'Sodium') are mitigated in code -- _fena tries VariableBag.number_exact() "
            "first, which is order-independent, before ever falling back to this fuzzy match. This "
            "table intentionally still reports the underlying fuzzy ambiguity so a future edit that "
            "removes the exact-match guard would be caught here, not just by a lower accuracy number."
        )
    else:
        print("\nNo ambiguous name collisions found (no query ever matched more than one entity in the same row).")

    if not unresolved_df.empty:
        print(f"\n{len(unresolved_df)} query pattern(s) with rows where nothing matched at all:")
        print(unresolved_df[["calculator_name", "queried_names"]].drop_duplicates().to_string(index=False))

    if args.output:
        per_calc_df.to_csv(args.output, index=False)
        match_path = Path(args.output).with_name(Path(args.output).stem + "_matches.csv")
        match_df.to_csv(match_path, index=False)
        print(f"\nWrote {args.output} and {match_path}")


if __name__ == "__main__":
    main()
