"""Run MedCalc-Bench-Verified through the repo's API-based evaluation surface."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlparse

import pandas as pd

from eval_batching import build_eval_batches
from prepare_hf_medcalc_bench import (
    DEFAULT_DATASET_REVISION,
    DEFAULT_DATASET_ID,
    build_default_output_path,
    convert_rows,
    load_hf_rows,
    filter_case_ids,
    local_dataset_provenance,
    maybe_sample,
    resolve_dataset_revision,
    resolve_local_output_root,
    normalize_split_name,
    save_csv,
)
from refinement.refiner import (
    RESTRICTED_DATA_ENV,
    JudgeProvider,
    create_client,
    ensure_endpoint_allowed,
    is_restricted_dataset_path,
    load_dotenv_files,
    restricted_flag_enabled,
)
from refinement.run_manifest import create_run_manifest, save_run_manifest
from refinement.io import JSONLLogger
from calculator_formulas import (
    FORMULA_MODES,
    canonical_name_matched,
    formula_present,
    get_formula,
    render_formula,
)
from tool_calculators import (
    TOOL_STATUS_COMPUTED,
    compute_tool_answer,
    has_tool_calculator,
    required_variable_names,
)
from general_math_tool import MathToolError, evaluate_math_ast
from program_sandbox import (
    STATUS_COMPUTED as PROGRAM_STATUS_COMPUTED,
    extract_program_source,
    run_program,
)


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

CHECKPOINT_SCHEMA_VERSION = 2
CHECKPOINT_SLOT_FIELD = "_checkpoint_slot"
CHECKPOINT_OPERATIONAL_ARGS = {
    "api_delay",
    "output_root",
    "retry_attempts",
    "retry_delay",
    "fresh_checkpoint",
}

NUMERIC_OUTPUT_TYPES = {"decimal", "integer"}
DATE_OUTPUT_TYPE = "date"
VALID_METHODS = [
    "direct",
    "zero_shot_cot",
    "one_shot_cot",
    "medcalc_semantic_gate",
    "medcalc_uncertainty_consistency_gate",
    "medcalc_selective_semantic_gate",
    "medcalc_bodhi_zero_shot_cot",
    "medcalc_bodhi_one_shot_cot",
    "medcalc_bodhi_real_two_pass",
    "medcalc_bodhi_tool_verified",
    "medcalc_tool_extract_solve",
    "medcalc_tool_formulate_solve",
    "medcalc_tool_open_book_solve",
    "medcalc_tool_formulate_solve_vote",
    "medcalc_tool_formulate_solve_repair",
    "medcalc_tool_program_solve",
    "medcalc_tool_router",
    "medcalc_open_book",
    "medcalc_open_book_bodhi",
    "medcalc_one_shot_self_consistency",
    "medcalc_open_book_self_consistency",
]
# Cost-matched baselines for the rebuttal (REBUTTAL_CHECKLIST.md Phase 1):
# N-candidate majority vote over a FIXED prompt (no diverse "approaches" like
# medcalc_semantic_gate, no verifier/gate/escalation), isolates whether
# BODHI-OS's win comes from the composite gate or just from spending more
# LLM calls (self-consistency) at equal budget.
SELF_CONSISTENCY_METHODS = {
    "medcalc_one_shot_self_consistency",   # one_shot_cot prompt, N samples, majority vote
    "medcalc_open_book_self_consistency",  # OB-F (formula-injected) prompt, N samples, majority vote
}
BODHI_BASE_METHODS = {
    "medcalc_bodhi_zero_shot_cot": "zero_shot_cot",
    "medcalc_bodhi_one_shot_cot": "one_shot_cot",
}
BODHI_METHODS = set(BODHI_BASE_METHODS)
UNCERTAINTY_WRAPPER_BASE_METHODS = {
    "medcalc_uncertainty_consistency_gate": "zero_shot_cot",
    **BODHI_BASE_METHODS,
}
UNCERTAINTY_WRAPPER_METHODS = set(UNCERTAINTY_WRAPPER_BASE_METHODS)
OPEN_BOOK_METHODS = {"medcalc_open_book"}
REAL_BODHI_TWO_PASS_METHODS = {"medcalc_bodhi_real_two_pass"}
TOOL_VERIFIED_BODHI_METHODS = {"medcalc_bodhi_tool_verified"}
TOOL_EXTRACT_SOLVE_METHODS = {"medcalc_tool_extract_solve"}
TOOL_FORMULATE_SOLVE_METHODS = {"medcalc_tool_formulate_solve"}
# E1: formula given as text (same oracle as medcalc_open_book), model translates it
# to a tree, SymPy computes. Isolates arithmetic with the formula held constant.
TOOL_OPEN_BOOK_SOLVE_METHODS = {"medcalc_tool_open_book_solve"}
# E2: k sampled trees, each evaluated, majority vote over the numeric answers.
TOOL_FORMULATE_VOTE_METHODS = {"medcalc_tool_formulate_solve_vote"}
# E3: one repair attempt that feeds the evaluator error back to the model.
TOOL_FORMULATE_REPAIR_METHODS = {"medcalc_tool_formulate_solve_repair"}
# Program-Solve: same contract as Formulate-Solve (no calculator name, no
# formula, no variable list) but the model writes a short Python function that
# program_sandbox runs, instead of a JSON expression tree. Half of the tree
# arm's cases never produced a valid tree, and the tree could not hold
# intermediate variables, multi-branch rules or dates; a program can.
TOOL_PROGRAM_SOLVE_METHODS = {"medcalc_tool_program_solve"}
ALL_FORMULATE_FAMILY_METHODS = (
    TOOL_FORMULATE_SOLVE_METHODS
    | TOOL_OPEN_BOOK_SOLVE_METHODS
    | TOOL_FORMULATE_VOTE_METHODS
    | TOOL_FORMULATE_REPAIR_METHODS
    | TOOL_PROGRAM_SOLVE_METHODS
)
TOOL_ROUTER_METHODS = {"medcalc_tool_router"}

# The single list of methods that never see the benchmark's gold variables.
# Kept next to the sets it unions so a new tool arm cannot be added without
# passing this line, and so entity_mode is resolved in exactly one place.
ENTITY_MODE_NONE_METHODS = (
    TOOL_EXTRACT_SOLVE_METHODS
    | TOOL_ROUTER_METHODS
    | TOOL_FORMULATE_SOLVE_METHODS
    | TOOL_PROGRAM_SOLVE_METHODS
)
OPEN_BOOK_BODHI_METHODS = {"medcalc_open_book_bodhi"}
SEMANTIC_GATE_APPROACHES = (
    "Use the relevant entities as calculator inputs. Return only the final answer.",
    "Check the relevant entities against the note, then return only the final answer.",
    "Identify the formula or score components from the question, then return only the final answer.",
)


@dataclass
class ScoreResult:
    is_correct: bool
    scoring_mode: str
    parsed_prediction: str
    normalized_prediction: str
    failure_reason: str


@dataclass
class ParsedCandidate:
    raw_prediction: str
    parsed_prediction: str
    normalized_prediction: str


@dataclass
class MethodExecutionResult:
    raw_prediction: str
    parsed_prediction: str
    normalized_prediction: str
    metadata: Dict[str, Any]


def _extraction_max_case_words(args: argparse.Namespace) -> int:
    """A5 must see labs the OS/OB 250-word cap would drop."""
    return int(getattr(args, "tool_extraction_max_case_words", 0))


def _unsupported_tool_result(calculator_name: str, *, tool_fallback: str) -> MethodExecutionResult:
    return MethodExecutionResult(
        raw_prediction="",
        parsed_prediction="",
        normalized_prediction="",
        metadata={
            "selection_source": "tool_abstained_unsupported",
            "tool_supported": False,
            "tool_status": "unsupported",
            "tool_error": f"unsupported deterministic calculator: {calculator_name}",
            "tool_fallback": tool_fallback,
            "abstained": True,
            "gate_triggered": True,
            "llm_call_count": 0,
        },
    )


def slugify_model(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_") or "model"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MedCalc-Bench-Verified via the API-based experiment surface"
    )
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET_ID)
    parser.add_argument(
        "--dataset-revision",
        type=str,
        default=DEFAULT_DATASET_REVISION,
        help="Hugging Face revision of the benchmark to load; pinned so the ground truth cannot drift",
    )
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--sample-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--provider",
        type=str,
        default=JudgeProvider.OPENAI.value,
        choices=[provider.value for provider in JudgeProvider],
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument(
        "--method",
        type=str,
        default="direct",
        choices=VALID_METHODS,
        help="Prompting/evaluation method to run for MedCalc-Bench",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Base directory for evaluation artifacts. Defaults to output/experiments/medcalc_bench "
             "for the Hub dataset, or output/experiments/<dataset directory name> when --dataset is a "
             "local directory, so a local dataset never writes into MedCalc-Bench's own tree.",
    )
    parser.add_argument("--retry-attempts", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=60.0)
    parser.add_argument("--api-delay", type=float, default=1.0)
    parser.add_argument("--n-batches", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument(
        "--fresh-checkpoint",
        action="store_true",
        help=(
            "Delete this run's checkpoint and lock file for its seed/config "
            "identity before starting, forcing a clean run from row 0. Rarely "
            "needed since the config hash already includes a hash of this "
            "source file, so a code change invalidates stale checkpoints "
            "automatically -- useful mainly to deliberately redo a run whose "
            "code and flags are unchanged."
        ),
    )
    parser.add_argument(
        "--max-case-words",
        type=int,
        default=250,
        help=(
            "Maximum patient-note words in OS/OB/AR candidate prompts. "
            "A5 extraction uses --tool-extraction-max-case-words instead."
        ),
    )
    parser.add_argument(
        "--one-shot-case-words",
        type=int,
        default=120,
        help=(
            "Patient-note word cap applied only to one_shot_cot (and BODHI "
            "wrappers that reuse that prompt). 120 is the historical hardcoded "
            "limit; pass 250 to match medcalc_open_book / zero_shot_cot."
        ),
    )
    parser.add_argument(
        "--sampling-mode",
        type=str,
        default="unique",
        choices=["unique", "bootstrap"],
        help="Batch sampling mode for evaluator execution",
    )
    parser.add_argument(
        "--icl-example-id",
        type=str,
        default=None,
        help="Use a fixed MedCalc one-shot example id for one_shot_cot",
    )
    parser.add_argument(
        "--icl-seed",
        type=int,
        default=42,
        help="Seed for deterministic one-shot example selection when no fixed id is provided",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=3,
        help="Number of candidate generations for medcalc_semantic_gate",
    )
    parser.add_argument(
        "--candidate-temperature",
        type=float,
        default=0.7,
        help="Sampling temperature for candidate generations in medcalc_semantic_gate",
    )
    parser.add_argument(
        "--verifier-risk-threshold",
        type=float,
        default=0.5,
        help="Risk threshold used by medcalc_uncertainty_consistency_gate",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=192,
        help="Maximum completion tokens for MedCalc prompts",
    )
    parser.add_argument(
        "--tool-extraction-max-tokens",
        type=int,
        default=512,
        help="Maximum completion tokens for structured tool-extraction JSON",
    )
    parser.add_argument(
        "--tool-extraction-max-case-words",
        type=int,
        default=0,
        help=(
            "Word cap for A5/AR extraction notes. 0 keeps the full note so "
            "labs after the OS/OB 250-word cut still get extracted."
        ),
    )
    parser.add_argument(
        "--tool-formulate-max-tokens",
        type=int,
        default=768,
        help=(
            "Maximum completion tokens for medcalc_tool_formulate_solve. The "
            "model returns a formula, its inputs and an expression tree, which "
            "is longer than the A5 variable list."
        ),
    )
    parser.add_argument(
        "--tool-program-max-tokens",
        type=int,
        default=1024,
        help=(
            "Maximum completion tokens for medcalc_tool_program_solve. A "
            "program with commented inputs is longer than an expression tree."
        ),
    )
    parser.add_argument(
        "--program-python-hint",
        action="store_true",
        help=(
            "Program-Solve: add two lines of generic Python guidance to the "
            "prompt, no clinical content. Variable names must be valid "
            "identifiers, and the notes write dates as month/day/year, which "
            "date.fromisoformat does not parse. Ablation for failures that "
            "are language and data format rather than formula or arithmetic."
        ),
    )
    parser.add_argument(
        "--program-repair-attempts",
        type=int,
        default=0,
        help=(
            "Program-Solve: corrective turns after a program fails to run, "
            "each handing the sandbox's own error (NameError, SyntaxError, a "
            "rejected import) back to the model. No clinical content, so a "
            "blind arm stays blind. 0 is the published one-shot arm."
        ),
    )
    parser.add_argument(
        "--program-votes",
        type=int,
        default=1,
        help=(
            "Program-Solve: number of sampled programs at "
            "--candidate-temperature, majority vote over the computed "
            "answers. 1 is the published greedy arm."
        ),
    )
    parser.add_argument(
        "--program-open-book",
        action="store_true",
        help=(
            "Program-Solve with the formula given as text and the gold "
            "entities present, exactly the inputs medcalc_open_book gets. "
            "The model translates the given formula into code instead of "
            "recalling it; no calculator function is looked up. Differencing "
            "against medcalc_open_book isolates execution, against the blind "
            "program arm isolates formula recall. Equivalent to passing both "
            "--program-formula-given and --program-entities-given."
        ),
    )
    parser.add_argument(
        "--program-formula-given",
        action="store_true",
        help=(
            "Program-Solve: give the calculator name and formula text "
            "without necessarily also giving gold entities (independent of "
            "--program-open-book, which gives both). With entities left at "
            "their default (extracted), isolates variable-extraction "
            "failure from formula-recall failure in the blind arm's "
            "confound."
        ),
    )
    parser.add_argument(
        "--program-entities-given",
        action="store_true",
        help=(
            "Program-Solve: give the gold entities without necessarily "
            "also giving the formula text (independent of "
            "--program-open-book). With the formula left recalled, "
            "isolates formula-recall failure from variable-extraction "
            "failure in the blind arm's confound."
        ),
    )
    parser.add_argument(
        "--unit-aware-extraction",
        action="store_true",
        help=(
            "Formulate-Solve and Program-Solve: require every input to be "
            "written first as found in the note with its unit, then converted "
            "to the unit the formula expects, with the factor. Ablation for "
            "unit slips (RR in ms vs s, albumin g/L vs g/dL)."
        ),
    )
    parser.add_argument(
        "--case-ids-file",
        type=str,
        default="",
        help=(
            "CSV with an `id` column (Note ID:Row Number): keep only those rows of the split, "
            "in the file's order, so a committed sample (analysis/testb_sample.py's "
            "datasets/testb/testb_ids.csv, 20 train cases per calculator) runs as a fixed set. "
            "Results get their own leaf, <file stem>_<leaf>, next to 'all', so a report that "
            "globs the full-set leaf never reads a sample by mistake."
        ),
    )
    parser.add_argument(
        "--calculator-subset",
        choices=["all", "covered"],
        default="all",
        help=(
            "'covered' keeps only the calculators tool_calculators.py "
            "implements (440 test cases), the set on which A5 is defined, so a "
            "development run pairs with A5 without running the other 660."
        ),
    )
    parser.add_argument(
        "--formulate-repair-attempts",
        type=int,
        default=1,
        help=(
            "Repair attempts for medcalc_tool_formulate_solve_repair. Each "
            "feeds the evaluator's error back to the model and asks for a "
            "corrected tree. 0 makes the arm identical to the plain one."
        ),
    )
    parser.add_argument(
        "--selective-gate-risk-policy",
        type=str,
        default="balanced",
        choices=["strict", "balanced"],
        help="Risk policy for medcalc_selective_semantic_gate",
    )
    parser.add_argument(
        "--selective-gate-max-tokens",
        type=int,
        default=96,
        help="Maximum completion tokens for medcalc_selective_semantic_gate passes",
    )
    parser.add_argument(
        "--entity-mode",
        choices=["gold", "none"],
        default="gold",
        help="Include gold relevant_entities in prompts or require extraction from the note",
    )
    parser.add_argument(
        "--suppress-formula",
        action="store_true",
        help="Suppress injected calculator formulas in open-book prompt builders",
    )
    parser.add_argument(
        "--formula-mode",
        choices=list(FORMULA_MODES),
        default="correct",
        help=(
            "Which formula block medcalc_open_book injects (issue #42): the calculator's own (correct) or a "
            "placebo (sibling_wrong, unrelated_fluent, name_obfuscated, shuffled_tokens); see "
            "calculator_formulas.render_formula. Only valid with medcalc_open_book."
        ),
    )
    parser.add_argument(
        "--formula-mapping-seed",
        type=int,
        default=0,
        help="Seed of the sibling / unrelated / shuffle mapping used by --formula-mode",
    )
    parser.add_argument(
        "--tool-fallback",
        choices=["llm", "abstain"],
        default="llm",
        help="On deterministic tool failure, call the LLM fallback or abstain",
    )
    return parser.parse_args()


def truncate_words(text: str, max_words: int) -> str:
    words = str(text).split()
    if max_words <= 0 or len(words) <= max_words:
        return str(text)
    return " ".join(words[:max_words])


def normalize_text(value: str) -> str:
    return " ".join(str(value).strip().lower().split())


def decimal_from_string(value: str) -> Optional[Decimal]:
    cleaned = str(value).strip().replace(",", "")
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except (InvalidOperation, ArithmeticError, ValueError):
        return None


def canonicalize_decimal(value: Decimal) -> str:
    try:
        normalized = value.normalize()
    except ArithmeticError:
        return str(value)
    if normalized == normalized.to_integral():
        try:
            return str(normalized.quantize(Decimal("1")))
        except ArithmeticError:
            # more digits than the decimal context holds (a model wrote e.g. 1E+50);
            # keep the value as a plain integer string so the row scores as wrong, not as a crash
            return format(normalized, "f")
    return format(normalized, "f").rstrip("0").rstrip(".") or "0"


def extract_numeric_candidates(text: str) -> List[Decimal]:
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?", text)
    parsed_values: List[Decimal] = []
    for candidate in matches:
        parsed = decimal_from_string(candidate)
        if parsed is not None:
            parsed_values.append(parsed)
    return parsed_values


def extract_answer_segment(text: str) -> str:
    stripped = str(text).strip()
    for pattern in (
        r"(?is)\bfinal answer\b\s*[:=-]\s*(.+)",
        r"(?is)\banswer\b\s*[:=-]\s*(.+)",
    ):
        match = re.search(pattern, stripped)
        if match:
            return match.group(1).strip()
    conversational_match = re.search(r"(?is)\bthe answer is\b\s+(.+)", stripped)
    if conversational_match:
        return conversational_match.group(1).strip()
    last_line = next((l.strip() for l in reversed(stripped.splitlines()) if l.strip()), "")
    return last_line or stripped


UNCERTAINTY_HEDGE_PATTERNS = (
    r"\buncertain\b",
    r"\bunsure\b",
    r"\bnot sure\b",
    r"\bnot certain\b",
    r"\bcannot determine\b",
    r"\bcan'?t determine\b",
    r"\binsufficient information\b",
    r"\binsufficient data\b",
    r"\bneed more (?:information|data)\b",
    r"\bmay be\b",
    r"\bmight be\b",
    r"\bpossible(?:ly)?\b",
)


@dataclass
class VerifierResult:
    label: str
    risk_score: float
    rationale: str
    signal_triggered: bool


def extract_answer_numeric(text: str) -> Optional[Decimal]:
    answer_segments = [extract_answer_segment(text), str(text).strip()]
    for segment in answer_segments:
        candidates = extract_numeric_candidates(segment)
        if candidates:
            return candidates[0]
    return None


def normalize_date_like(value: str) -> str:
    stripped = str(value).strip()
    # Duration-style answers (e.g. gestational age: "(14 weeks, 1 day)") are not
    # calendar dates -- pd.to_datetime silently fails on them and falls back to
    # a bare lowercase/whitespace normalization that does NOT canonicalize
    # singular/plural ("day" vs "days") or tuple-quoting, so semantically
    # identical answers (model: "(14 weeks, 1 day)" vs ground truth:
    # "('14 weeks', '1 days')") were scored as wrong. Detect and compare these
    # as canonical (weeks, days) integers instead of raw text.
    weeks_match = re.search(r"(\d+)\s*weeks?\b", stripped, re.IGNORECASE)
    days_match = re.search(r"(\d+)\s*days?\b", stripped, re.IGNORECASE)
    if weeks_match and days_match:
        return f"{int(weeks_match.group(1))}w{int(days_match.group(1))}d"
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return normalize_text(value)
    try:
        return parsed.strftime("%Y-%m-%d")
    except (NotImplementedError, ValueError, OverflowError):
        # pandas parses years far outside Python's datetime range, and then
        # Timestamp.strftime raises NotImplementedError on them. A model that
        # hallucinates a year like 9999 therefore killed the whole run rather
        # than scoring one case wrong. Fall back to text comparison, which is
        # what an unparseable answer already gets.
        return normalize_text(value)


def parse_candidate_prediction(raw_prediction: str, output_type: str) -> ParsedCandidate:
    normalized_output_type = normalize_text(output_type)
    if normalized_output_type in NUMERIC_OUTPUT_TYPES:
        parsed_prediction = extract_answer_numeric(raw_prediction)
        if parsed_prediction is None:
            return ParsedCandidate(
                raw_prediction=raw_prediction,
                parsed_prediction="",
                normalized_prediction="",
            )
        normalized_prediction = canonicalize_decimal(parsed_prediction)
        return ParsedCandidate(
            raw_prediction=raw_prediction,
            parsed_prediction=normalized_prediction,
            normalized_prediction=normalized_prediction,
        )

    answer_segment = extract_answer_segment(raw_prediction)
    if normalized_output_type == DATE_OUTPUT_TYPE:
        normalized_prediction = normalize_date_like(answer_segment)
        return ParsedCandidate(
            raw_prediction=raw_prediction,
            parsed_prediction=normalized_prediction,
            normalized_prediction=normalized_prediction,
        )

    normalized_prediction = normalize_text(answer_segment)
    return ParsedCandidate(
        raw_prediction=raw_prediction,
        parsed_prediction=normalized_prediction,
        normalized_prediction=normalized_prediction,
    )


def build_base_instruction(method: str, output_type: str) -> str:
    if method == "direct":
        instruction = (
            "Read the patient note and answer the medical calculation question. "
            "Return only the final answer with no explanation."
        )
    else:
        instruction = (
            "Read the patient note and solve the medical calculation question. "
            "Reason step by step, then end with a line starting exactly with 'Final answer:'."
        )

    if output_type in NUMERIC_OUTPUT_TYPES:
        instruction += " If the answer is numeric, the final answer line must contain only the final numeric value."
    elif output_type == DATE_OUTPUT_TYPE:
        instruction += " If the answer is a date, the final answer line must contain only the final date."
    return instruction


def format_case_block(
    case_text: str,
    question: str,
    relevant_entities: str,
    max_case_words: int,
) -> str:
    truncated_case_text = truncate_words(case_text, max_case_words)
    entities_block = (
        f"Relevant entities:\n{relevant_entities}\n\n" if str(relevant_entities).strip() else ""
    )
    return (
        f"{entities_block}"
        f"Patient note:\n{truncated_case_text}\n\n"
        f"Question:\n{question}"
    )


def format_semantic_gate_case_block(
    case_text: str,
    question: str,
    relevant_entities: str,
    max_case_words: int,
) -> str:
    truncated_case_text = truncate_words(case_text, max_case_words)
    entities_block = (
        f"Relevant entities:\n{relevant_entities}\n\n" if str(relevant_entities).strip() else ""
    )
    return (
        f"Question:\n{question}\n\n"
        f"{entities_block}"
        f"Patient note:\n{truncated_case_text}"
    )


def _combine_word_caps(first: int, second: int) -> int:
    positive = [cap for cap in (first, second) if cap > 0]
    return min(positive) if positive else 0


def format_one_shot_example(example: Dict[str, Any], max_case_words: int) -> str:
    example_case_words = 24 if max_case_words <= 0 else min(max_case_words, 24)
    case_block = format_case_block(
        case_text=str(example["case_text"]),
        question=str(example["question"]),
        relevant_entities=str(example.get("relevant_entities", "")),
        max_case_words=example_case_words,
    )
    explanation = truncate_words(
        str(example.get("ground_truth_explanation", "")).strip()
        or "Use the calculator inputs from the note and solve directly.",
        40,
    )
    final_answer = str(example["ground_truth_answer"]).strip()
    return (
        "Worked example:\n"
        f"{case_block}\n\n"
        f"Reasoning:\n{explanation}\n\n"
        f"Final answer: {final_answer}"
    )


def build_prompt(
    *,
    method: str,
    case_text: str,
    question: str,
    output_type: str,
    relevant_entities: str,
    max_case_words: int,
    icl_example: Optional[Dict[str, Any]] = None,
    one_shot_case_words: int = 120,
) -> str:
    effective_method = BODHI_BASE_METHODS.get(method, method)
    instruction_method = (
        "direct"
        if effective_method in {"medcalc_semantic_gate", "medcalc_selective_semantic_gate"}
        else effective_method
    )
    instruction = build_base_instruction(instruction_method, output_type)
    case_word_limit = (
        _combine_word_caps(max_case_words, one_shot_case_words)
        if effective_method == "one_shot_cot"
        else max_case_words
    )
    case_block = format_case_block(
        case_text=case_text,
        question=question,
        relevant_entities=relevant_entities,
        max_case_words=case_word_limit,
    )

    if effective_method == "one_shot_cot":
        if icl_example is None:
            raise ValueError("one_shot_cot requires an ICL example")
        return (
            f"{instruction}\n\n"
            f"{format_one_shot_example(icl_example, max_case_words)}\n\n"
            "Now solve the real case.\n\n"
            f"{case_block}\n\n"
            "Reasoning:\n"
        )

    if method in {
        "zero_shot_cot",
        *UNCERTAINTY_WRAPPER_METHODS,
    }:
        return f"{instruction}\n\n{case_block}\n\nReasoning:\n"

    return f"{instruction}\n\n{case_block}\n\nFinal answer:"


def build_semantic_gate_candidate_prompt(
    *,
    case_text: str,
    question: str,
    output_type: str,
    relevant_entities: str,
    max_case_words: int,
    approach_index: int,
) -> str:
    approach = SEMANTIC_GATE_APPROACHES[
        approach_index % len(SEMANTIC_GATE_APPROACHES)
    ]
    instruction = (
        "Answer this medical calculator question. "
        f"{approach}"
    )
    normalized_output_type = normalize_text(output_type)
    if normalized_output_type in NUMERIC_OUTPUT_TYPES:
        instruction += " Numeric answers must be only the final number."
    elif normalized_output_type == DATE_OUTPUT_TYPE:
        instruction += " Date answers must be only the final date."
    case_block = format_semantic_gate_case_block(
        case_text=case_text,
        question=question,
        relevant_entities=relevant_entities,
        max_case_words=max_case_words,
    )
    return f"{instruction}\n\n{case_block}\n\nFinal answer:"


def _formula_block_text(
    calculator_name: str, suppress_formula: bool, formula_mode: str, formula_mapping_seed: int
) -> str:
    """The formula text an open-book prompt injects. The default path (mode correct, not suppressed) is exactly
    get_formula, so every prompt that existed before --formula-mode keeps its hash."""
    if suppress_formula:
        return ""
    if formula_mode == "correct":
        return get_formula(calculator_name)
    text, _ = render_formula(calculator_name, formula_mode, formula_mapping_seed)
    return text


FORMULA_PROVENANCE_COLUMNS = (
    "formula_mode", "formula_mapping_seed", "formula_source_calculator", "formula_text_hash", "formula_word_count",
)


def formula_provenance(
    calculator_name: str, *, suppress_formula: bool, formula_mode: str, formula_mapping_seed: int
) -> Dict[str, Any]:
    """The per-row formula columns (issue #42): mode, mapping seed, source calculator, text hash and word count."""
    if suppress_formula:
        return {
            "formula_mode": "none",
            "formula_mapping_seed": formula_mapping_seed,
            "formula_source_calculator": "",
            "formula_text_hash": hashlib.sha256(b"").hexdigest(),
            "formula_word_count": 0,
        }
    _, prov = render_formula(calculator_name, formula_mode, formula_mapping_seed)
    return {k: prov[k] for k in FORMULA_PROVENANCE_COLUMNS}


def build_open_book_prompt(
    *,
    case_text: str,
    question: str,
    output_type: str,
    relevant_entities: str,
    max_case_words: int,
    calculator_name: str,
    suppress_formula: bool = False,
    formula_mode: str = "correct",
    formula_mapping_seed: int = 0,
) -> str:
    """Build a prompt with the calculator formula injected (open-book condition)."""
    formula = _formula_block_text(calculator_name, suppress_formula, formula_mode, formula_mapping_seed)
    formula_block = (
        f"Calculator formula:\n{formula}\n\n" if formula else ""
    )
    instruction = build_base_instruction("zero_shot_cot", output_type)
    case_block = format_case_block(
        case_text=case_text,
        question=question,
        relevant_entities=relevant_entities,
        max_case_words=max_case_words,
    )
    return f"{instruction}\n\n{formula_block}{case_block}\n\nReasoning:\n"


def build_bodhi_pass1_prompt(
    *,
    case_text: str,
    question: str,
    relevant_entities: str,
    max_case_words: int,
    calculator_name: str,
) -> str:
    """Build the closed-book BODHI real two-pass Pass 1 prompt."""
    formula_hint = f"\nThe relevant calculator is: {calculator_name}."
    case_block = format_case_block(
        case_text=case_text,
        question=question,
        relevant_entities=relevant_entities,
        max_case_words=max_case_words,
    )
    return (
        "You are analyzing a clinical calculation task before computing the answer.\n"
        f"{formula_hint}\n\n"
        f"{case_block}\n\n"
        "Before computing, analyze the problem:\n"
        "1. Identify the calculator or scoring system required.\n"
        "2. List every variable the formula needs.\n"
        "3. For each variable, extract its value from the patient note. If a value is missing or ambiguous, state so.\n"
        "4. Flag any required unit conversions.\n"
        "5. Rate your overall extraction confidence: HIGH, MEDIUM, or LOW.\n\n"
        "Return ONLY a JSON object with this structure:\n"
        '{"calculator": "...", "variables": [{"name": "...", "value": "...", "unit": "...", "missing": false, "ambiguous": false}], "unit_conversions": ["..."], "confidence": "HIGH|MEDIUM|LOW", "flags": ["..."]}\n'
        "JSON:"
    )


def build_bodhi_pass2_prompt(
    *,
    case_text: str,
    question: str,
    output_type: str,
    relevant_entities: str,
    max_case_words: int,
    pass1_analysis: str,
) -> str:
    """Build the BODHI real two-pass Pass 2 (computation) prompt."""
    instruction = build_base_instruction("zero_shot_cot", output_type)
    case_block = format_case_block(
        case_text=case_text,
        question=question,
        relevant_entities=relevant_entities,
        max_case_words=max_case_words,
    )
    return (
        f"{instruction}\n\n"
        f"{case_block}\n\n"
        f"Your prior analysis:\n{pass1_analysis}\n\n"
        "Using the analysis above, now compute the final answer.\n"
        "- If any variables were marked missing, state your assumption.\n"
        "- Show all unit conversions explicitly.\n"
        "- If extraction confidence was LOW, note what alternative values you considered.\n"
        "End with a line starting exactly with 'Final answer:'.\n\n"
        "Reasoning:\n"
    )


def build_open_book_bodhi_pass1_prompt(
    *,
    case_text: str,
    question: str,
    relevant_entities: str,
    max_case_words: int,
    calculator_name: str,
    suppress_formula: bool = False,
    required_variables: Sequence[str] = (),
    formula_mode: str = "correct",
    formula_mapping_seed: int = 0,
) -> str:
    """Build structured extraction with an optional formula and solver contract."""
    formula = _formula_block_text(calculator_name, suppress_formula, formula_mode, formula_mapping_seed)
    formula_block = (
        f"Calculator: {calculator_name}\nFormula:\n{formula}\n"
        if formula
        else f"Calculator: {calculator_name}\n"
    )
    required_variable_lines = []
    for name in required_variables:
        alternatives = [part.strip() for part in name.split(" or ")]
        if len(alternatives) > 1:
            required_variable_lines.append(
                "- one of: "
                + " OR ".join(alternatives)
                + " (output only the selected name exactly)"
            )
        else:
            required_variable_lines.append(f"- {name}")
    required_variables_block = (
        "The deterministic solver requires these variable names:\n"
        + "\n".join(required_variable_lines)
        + "\n"
        if required_variable_lines
        else ""
    )
    case_block = format_case_block(
        case_text=case_text,
        question=question,
        relevant_entities=relevant_entities,
        max_case_words=max_case_words,
    )
    if formula:
        introduction = (
            "You are analyzing a clinical calculation task. "
            "The full calculator formula is provided below.\n\n"
        )
        extraction_instruction = (
            "Using the formula above, extract every required variable "
            "from the patient note:\n"
        )
        variable_list_instruction = "1. List each variable the formula needs.\n"
    elif required_variables:
        introduction = (
            "You are extracting structured inputs for a deterministic "
            "clinical calculator. Do not calculate the answer.\n\n"
        )
        extraction_instruction = (
            "Extract the solver inputs from the patient note using exactly "
            "the variable names listed above:\n"
        )
        variable_list_instruction = "1. List each solver input named above.\n"
    else:
        introduction = (
            "You are analyzing a clinical calculation task. The calculator "
            "name is provided below; infer the required variables from the "
            "patient note.\n\n"
        )
        extraction_instruction = (
            "Extract every required variable from the patient note:\n"
        )
        variable_list_instruction = "1. List each variable the calculator needs.\n"
    return (
        f"{introduction}"
        f"{formula_block}"
        f"{required_variables_block}\n"
        f"{case_block}\n\n"
        f"{extraction_instruction}"
        f"{variable_list_instruction}"
        "2. For each variable, extract its value from the note. If missing or ambiguous, say so.\n"
        "3. Flag required unit conversions.\n"
        "4. Rate your overall extraction confidence: HIGH, MEDIUM, or LOW.\n\n"
        "Return ONLY a JSON object with this structure:\n"
        '{"calculator": "...", "variables": [{"name": "...", "value": "...", "unit": "...", "missing": false, "ambiguous": false}], "unit_conversions": ["..."], "confidence": "HIGH|MEDIUM|LOW", "flags": ["..."]}\n'
        "JSON:"
    )


def parse_bodhi_pass1_json(raw: str) -> dict:
    """Extract, validate, and normalize the JSON block from Pass 1 output."""
    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            if not isinstance(parsed, dict):
                return {}
            variables = parsed.get("variables", [])
            if variables is None:
                variables = []
            if not isinstance(variables, list):
                variables = []
            normalized_variables = []
            missing_or_ambiguous = 0
            for variable in variables:
                if not isinstance(variable, dict):
                    continue
                normalized_variable = {
                    "name": str(variable.get("name", "")),
                    "value": str(variable.get("value", "")),
                    "unit": str(variable.get("unit", "")),
                    "missing": bool(variable.get("missing", False)),
                    "ambiguous": bool(variable.get("ambiguous", False)),
                }
                if normalized_variable["missing"] or normalized_variable["ambiguous"]:
                    missing_or_ambiguous += 1
                normalized_variables.append(normalized_variable)
            parsed["variables"] = normalized_variables
            confidence = str(parsed.get("confidence", "")).strip().upper()
            if confidence not in {"HIGH", "MEDIUM", "LOW"}:
                confidence = "LOW" if missing_or_ambiguous else "MEDIUM"
            if missing_or_ambiguous and confidence == "HIGH":
                confidence = "MEDIUM"
            parsed["confidence"] = confidence
            flags = parsed.get("flags", [])
            parsed["flags"] = flags if isinstance(flags, list) else [str(flags)]
            unit_conversions = parsed.get("unit_conversions", [])
            parsed["unit_conversions"] = (
                unit_conversions if isinstance(unit_conversions, list) else [str(unit_conversions)]
            )
            parsed["schema_valid"] = bool(normalized_variables)
            parsed["missing_or_ambiguous_count"] = missing_or_ambiguous
            return parsed
    except (json.JSONDecodeError, AttributeError):
        pass
    return {}


FORMULATE_SOLVE_OPERATORS = (
    "add", "sub", "mul", "div", "pow", "neg", "abs", "sqrt", "log", "exp", "min", "max",
    "lt", "le", "gt", "ge", "eq", "ne",
)


UNIT_AWARE_TREE_INSTRUCTION = (
    "   For every input, first write the value exactly as the note gives it "
    "with its unit, then the value converted to the unit the formula expects "
    "and the factor you used, as a list under \"inputs\": "
    '[{"name": "...", "value_in_note": number, "unit_in_note": "...", '
    '"value_used": number, "unit_used": "...", "factor": number}]. '
    "Every entry of \"variables\" must equal the matching \"value_used\". "
    "Common traps: an RR interval given in ms must become seconds (or be "
    "derived as 60 / heart rate), albumin in g/L must become g/dL (divide "
    "by 10), weight in lb must become kg (multiply by 0.4536), height in "
    "inches must become cm (multiply by 2.54), creatinine in "
    "micromol/L must become mg/dL (divide by 88.4).\n"
)
UNIT_AWARE_PROGRAM_INSTRUCTION = (
    "   For every input write two lines: the raw value with the unit the "
    "note uses, then the converted value with the unit the formula expects "
    "and the factor, for example\n"
    "   albumin_g_l = 28.0  # note: 28 g/L\n"
    "   albumin = albumin_g_l / 10  # g/dL, formula unit\n"
    "   Common traps: an RR interval given in ms must become seconds (or be "
    "derived as 60 / heart rate), albumin in g/L must become g/dL, weight "
    "in lb must become kg (x 0.4536), height in inches must become cm "
    "(x 2.54), creatinine in micromol/L must become mg/dL (/ 88.4).\n"
)


PROGRAM_PYTHON_HINT = (
    "Two things about the language and the note, not about the calculation:\n"
    "- Variable names must be valid Python identifiers: lowercase words joined "
    "by underscores. Never copy the calculation's name into a variable name; "
    "`qt_c Bazett = ...` is a syntax error, `qtc = ...` is not.\n"
    "- The notes write dates as month/day/year, which `date.fromisoformat` "
    "cannot read. Take the three numbers from the text yourself and build the "
    "value with `date(year, month, day)`; add and subtract with `timedelta`.\n\n"
)

def build_program_solve_prompt(
    *,
    case_text: str,
    question: str,
    max_case_words: int,
    unit_aware: bool = False,
    open_book_formula: str = "",
    open_book_calculator: str = "",
    relevant_entities: str = "",
    python_hint: bool = False,
) -> str:
    """Program-Solve: the same contract as Formulate-Solve (no calculator
    name, no formula text, no variable list; only the note and the question)
    but the model answers with a short Python function that program_sandbox
    executes. Nothing calculator-specific is in the prompt or the sandbox.

    With open_book_formula the formula text and the gold entities are given,
    exactly as medcalc_open_book gives them; the model then translates the
    given formula into code instead of recalling it. The two inputs are
    independent: open_book_calculator alone gives the formula (calculator
    name and, when non-empty, open_book_formula's text) without entities;
    a non-empty relevant_entities alone gives the entities without the
    formula. This decomposes the blind arm's confound (both recalled) into
    its two cells."""
    formula_given = bool(open_book_calculator)
    entities_given = bool(str(relevant_entities).strip())
    case_block = format_case_block(
        case_text=case_text,
        question=question,
        relevant_entities=relevant_entities,
        max_case_words=max_case_words,
    )
    unit_step = UNIT_AWARE_PROGRAM_INSTRUCTION if unit_aware else ""
    if formula_given:
        formula_block = (
            f"Calculator: {open_book_calculator}\nFormula:\n{open_book_formula}\n\n"
            if open_book_formula
            else f"Calculator: {open_book_calculator}\n\n"
        )
        if entities_given:
            # Unchanged from the original open-book wording (E4/E5): both
            # inputs given, byte-identical to what those arms already ran.
            intro = (
                "You are solving a clinical calculation task. The calculator and "
                "its formula are given below. You do not have a calculator "
                "library: read the inputs the given formula needs from the note "
                "and the relevant entities, and write a short Python function "
                "that computes the answer with that formula. A separate sandbox "
                "runs the function; do not compute the final number yourself.\n\n"
                f"{formula_block}"
            )
        else:
            # New cell: formula given, entities withheld -- no extracted
            # entity list exists, so the model must read inputs from the note.
            intro = (
                "You are solving a clinical calculation task. The calculator and "
                "its formula are given below. You do not have a calculator "
                "library and no extracted entity list: read the inputs the given "
                "formula needs directly from the note, and write a short Python "
                "function that computes the answer with that formula. A separate "
                "sandbox runs the function; do not compute the final number "
                "yourself.\n\n"
                f"{formula_block}"
            )
        formula_step = (
            "2. Write the given formula or scoring rules in a comment, as "
            "given above. Use the formula as written; do not substitute "
            "another version you remember.\n"
        )
    else:
        if entities_given:
            # New cell: formula recalled, entities given.
            intro = (
                "You are solving a clinical calculation task. You do not have a "
                "calculator library. You decide which calculation the question asks "
                "for, you recall its formula or scoring rules yourself, the "
                "relevant entities you need are given below, and you write a short "
                "Python function that computes the answer. A separate sandbox runs "
                "the function; do not compute the final number yourself.\n\n"
            )
        else:
            # Unchanged from the original blind wording (E1 and its levers):
            # byte-identical to what those arms already ran.
            intro = (
                "You are solving a clinical calculation task. You do not have a "
                "calculator library. You decide which calculation the question asks "
                "for, you recall its formula or scoring rules yourself, you read the "
                "inputs from the note, and you write a short Python function that "
                "computes the answer. A separate sandbox runs the function; do not "
                "compute the final number yourself.\n\n"
            )
        formula_step = (
            "2. Write the formula or the scoring rules in a comment, as you know "
            "them. Do not invent one; if you do not know it, say so in the "
            "comment and still write your best attempt.\n"
        )
    return (
        f"{intro}"
        f"{case_block}\n\n"
        "Write the function like this:\n"
        "1. Name the calculation in a comment on the first line.\n"
        f"{formula_step}"
        "3. Assign each input the formula needs to a variable, with a comment "
        "giving the value and unit as written in the note. Convert to the "
        "unit the formula expects before using it. Use True or False for "
        "yes/no criteria.\n"
        f"{unit_step}"
        "4. Compute with ordinary Python arithmetic, if/else for rules with "
        "thresholds, and the math and datetime modules. Intermediate "
        "variables are fine.\n"
        "5. Return the final value from solve(): a number; a datetime.date "
        "for a calendar date; or a tuple (weeks, days) for a gestational "
        "age.\n"
        "6. If an input is missing from the note or ambiguous, write "
        "missing = [\"name\"] at module level and still return your best "
        "computation.\n\n"
        "Only math, datetime, time and calendar may be imported. No input(), no files, no "
        "other modules, no printing.\n\n"
        f"{PROGRAM_PYTHON_HINT if python_hint else ''}"
        "Return ONLY one Python code block:\n"
        "```python\n"
        "# Calculation: ...\n"
        "# Formula: ...\n"
        "import math\n"
        "from datetime import date, timedelta\n\n"
        "def solve():\n"
        "    ...\n"
        "    return answer\n"
        "```\n"
    )


def build_formulate_solve_prompt(
    *,
    case_text: str,
    question: str,
    max_case_words: int,
    unit_aware: bool = False,
) -> str:
    """Formulate-Solve: the model names the calculation, writes the formula
    itself, reads the inputs, and emits an expression tree. It is told nothing
    about which calculator applies and is given no formula text and no
    variable list; the only hints are the note and the question. A separate
    exact evaluator (general_math_tool.evaluate_math_ast) computes the tree."""
    case_block = format_case_block(
        case_text=case_text,
        question=question,
        relevant_entities="",
        max_case_words=max_case_words,
    )
    operators = ", ".join(f'"{op}"' for op in FORMULATE_SOLVE_OPERATORS)
    return (
        "You are solving a clinical calculation task. You do not have a calculator "
        "library. You decide which calculation the question asks for, you write its "
        "formula yourself, and a separate exact evaluator computes it. Do not compute "
        "the final number yourself.\n\n"
        f"{case_block}\n\n"
        "Steps:\n"
        "1. Name the calculation the question asks for.\n"
        "2. Write its formula in one line, as you know it. Do not invent one; if you "
        "do not know it, say so under \"missing\".\n"
        "3. Read every input the formula needs from the note. Convert each to the unit "
        "the formula expects and give the converted number. For yes/no criteria use 1 "
        "for present and 0 for absent.\n"
        f"{UNIT_AWARE_TREE_INSTRUCTION if unit_aware else ''}"
        "4. Write the formula as an expression tree using only these node forms:\n"
        '   {"number": 1.5}\n'
        '   {"var": "name"}\n'
        f'   {{"op": one of {operators}, "args": [...]}}\n'
        '   "sub", "div", "pow" and the comparisons "lt", "le", "gt", "ge", "eq", "ne" '
        'take exactly two args; "neg", "abs", "sqrt", "log" (natural log) and "exp" '
        'take one; "add", "mul", "min" and "max" take two to eight. Every "var" must '
        "be a key of \"variables\". Variable names may be written the way a clinician "
        "would write them, including spaces, signs and units, for example "
        "\"measured calcium\", \"Na+\" or \"Weight (kg)\"; use the same spelling in "
        "\"variables\" and in every \"var\".\n"
        "   A comparison returns 1 when it holds and 0 otherwise, so write a threshold "
        "rule directly in the tree rather than deciding it yourself. For example "
        '"2 points if age is 75 or over" is '
        '{"op": "mul", "args": [{"number": 2}, {"op": "ge", "args": [{"var": "age"}, '
        '{"number": 75}]}]}, and a criteria count is those terms added together.\n'
        "5. If any input is missing from the note or ambiguous, list its name under "
        '"missing" and still return the tree.\n\n'
        "Return ONLY a JSON object with this structure:\n"
        '{"calculation": "...", "formula_text": "...", "variables": {"name": number}, '
        '"expression": {...}, "missing": ["..."], "confidence": "HIGH|MEDIUM|LOW"}\n'
        "JSON:"
    )


def _first_json_object(raw: str) -> str:
    """Return the first balanced {...} block in raw, or '' if none."""
    start = raw.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(raw)):
            char = raw[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return raw[start : index + 1]
        start = raw.find("{", start + 1)
    return ""


def parse_formulate_solve_json(raw: str) -> dict:
    """Validate and normalize the Formulate-Solve JSON. Returns {} when there
    is no usable object. schema_valid requires a dict expression and at least
    one numeric variable; non-numeric variable values are moved to missing."""
    block = _first_json_object(raw)
    if not block:
        return {}
    try:
        parsed = json.loads(block)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    raw_variables = parsed.get("variables", {})
    variables: Dict[str, float] = {}
    missing: List[str] = []
    if isinstance(raw_variables, dict):
        for name, value in raw_variables.items():
            key = str(name)
            if isinstance(value, bool):
                variables[key] = float(value)
                continue
            if isinstance(value, (int, float)):
                variables[key] = float(value)
                continue
            try:
                variables[key] = float(str(value).strip())
            except ValueError:
                missing.append(key)
    raw_missing = parsed.get("missing", [])
    if isinstance(raw_missing, list):
        missing.extend(str(item) for item in raw_missing if str(item).strip())
    elif str(raw_missing).strip():
        missing.append(str(raw_missing))
    expression = parsed.get("expression")
    confidence = str(parsed.get("confidence", "")).strip().upper()
    if confidence not in {"HIGH", "MEDIUM", "LOW"}:
        confidence = "LOW" if missing else "MEDIUM"
    if missing and confidence == "HIGH":
        confidence = "MEDIUM"
    return {
        "calculation": str(parsed.get("calculation", "")),
        "formula_text": str(parsed.get("formula_text", "")),
        "variables": variables,
        "expression": expression if isinstance(expression, dict) else None,
        "missing": missing,
        "confidence": confidence,
        "schema_valid": isinstance(expression, dict) and bool(variables),
    }


def _expression_variable_names(node: Any) -> set:
    """Every 'var' name referenced anywhere in an expression tree.

    Used to filter the model's self-reported "missing" list down to names
    the tree actually needs -- the model sometimes flags an irrelevant field
    (e.g. the patient's name) as missing even though it never enters the
    computation, and that should not trigger an abstain."""
    if not isinstance(node, dict):
        return set()
    if "var" in node:
        return {str(node["var"])}
    args = node.get("args")
    if isinstance(args, list):
        names: set = set()
        for arg in args:
            names |= _expression_variable_names(arg)
        return names
    return set()


def build_open_book_solve_prompt(
    *,
    case_text: str,
    question: str,
    relevant_entities: str,
    max_case_words: int,
    calculator_name: str,
) -> str:
    """E1. The formula is given as text, exactly as medcalc_open_book gives it,
    and the gold entities are present, so the only difference from that arm is
    who executes: the model translates the given formula into an expression
    tree and the evaluator computes it. No calculator function is looked up and
    no clinical constant lives in the evaluator; the formula comes from the
    prompt, so this measures arithmetic execution with formula recall and
    extraction held constant."""
    formula = get_formula(calculator_name)
    case_block = format_case_block(
        case_text=case_text,
        question=question,
        relevant_entities=relevant_entities,
        max_case_words=max_case_words,
    )
    operators = ", ".join(f'"{op}"' for op in FORMULATE_SOLVE_OPERATORS)
    formula_block = (
        f"Calculator: {calculator_name}\nFormula:\n{formula}\n"
        if formula
        else f"Calculator: {calculator_name}\n"
    )
    return (
        "You are solving a clinical calculation task. The formula is given "
        "below. Do not compute the final number yourself: translate the given "
        "formula into an expression tree and a separate exact evaluator will "
        "compute it.\n\n"
        f"{formula_block}\n"
        f"{case_block}\n\n"
        "Steps:\n"
        "1. Read every input the formula above needs, from the note and the "
        "relevant entities. Convert each to the unit the formula expects and "
        "give the converted number. For yes/no criteria use 1 for present and "
        "0 for absent.\n"
        "2. Write the given formula as an expression tree using only these "
        "node forms:\n"
        '   {"number": 1.5}\n'
        '   {"var": "name"}\n'
        f'   {{"op": one of {operators}, "args": [...]}}\n'
        '   "sub", "div", "pow" and the comparisons "lt", "le", "gt", "ge", '
        '"eq", "ne" take exactly two args; "neg", "abs", "sqrt", "log" '
        '(natural log) and "exp" take one; "add", "mul", "min" and "max" take '
        'two to eight. Every "var" must be a key of "variables".\n'
        "   A comparison returns 1 when it holds and 0 otherwise, so write a "
        "threshold rule directly in the tree rather than deciding it "
        'yourself: "2 points if age is 75 or over" is '
        '{"op": "mul", "args": [{"number": 2}, {"op": "ge", "args": '
        '[{"var": "age"}, {"number": 75}]}]}.\n'
        "3. If any input is missing from the note or ambiguous, list its name "
        'under "missing" and still return the tree.\n\n'
        "Return ONLY a JSON object with this structure:\n"
        '{"calculation": "...", "formula_text": "...", "variables": '
        '{"name": number}, "expression": {...}, "missing": ["..."], '
        '"confidence": "HIGH|MEDIUM|LOW"}\n'
        "JSON:"
    )


def build_formulate_repair_prompt(*, previous_prompt: str, previous_raw: str, error: str) -> str:
    """E3. One corrective turn: the evaluator's own error is handed back."""
    return (
        f"{previous_prompt}\n\n"
        "Your previous reply could not be evaluated.\n\n"
        f"Previous reply:\n{previous_raw}\n\n"
        f"Error from the evaluator:\n{error}\n\n"
        "Return a corrected JSON object in exactly the structure above. Use "
        "only the listed operators, make every \"var\" a key of "
        '"variables", and list under "missing" only inputs the tree actually '
        "needs and the note does not contain.\n"
        "JSON:"
    )


def build_program_repair_prompt(*, previous_prompt: str, previous_raw: str, error: str) -> str:
    """Program-Solve, one corrective turn: the sandbox's own error is handed
    back. Nothing about the calculation is added, so a blind arm stays blind."""
    return (
        f"{previous_prompt}\n\n"
        "Your previous program could not be run.\n\n"
        f"Previous reply:\n{previous_raw}\n\n"
        f"Error from the sandbox:\n{error}\n\n"
        "Return the complete corrected program in one ```python block, in "
        "exactly the format described above. Define every variable you use "
        "from the note before using it; only math, datetime, time and "
        "calendar may be imported."
    )


class _VoteResult:
    """Minimal stand-in so a vote winner flows through the shared metadata
    builder, which only reads .answer, .expression and .variables_used."""

    def __init__(self, answer: str):
        self.answer = answer
        self.expression = "majority_vote"
        self.variables_used: Dict[str, float] = {}


def solve_formulation(payload: dict) -> tuple:
    """Evaluate a parsed formulation. Returns (result, status, error).

    Shared by every arm in the formulate family so the abstain semantics can
    never drift between them."""
    if not payload.get("schema_valid"):
        return None, "formulation_invalid", (
            "formulation JSON lacked an expression tree or numeric variables"
        )
    referenced = _expression_variable_names(payload["expression"])
    relevant_missing = [n for n in payload.get("missing", []) if n in referenced]
    if relevant_missing:
        return None, "formulation_invalid", (
            "formulation marked inputs missing or ambiguous: "
            + ", ".join(relevant_missing)
        )
    try:
        return evaluate_math_ast(payload["expression"], payload["variables"]), TOOL_STATUS_COMPUTED, ""
    except (MathToolError, ValueError, TypeError) as exc:
        return None, "computation_error", str(exc)


def build_formulate_metadata(
    *,
    payload: dict,
    tool_result: Any,
    tool_status: str,
    tool_error: str,
    raw: str,
    prompt: str,
    prompt_tokens: int,
    completion_tokens: int,
    llm_call_count: int,
    normalized_prediction: str,
    max_case_words: int,
    max_tokens: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The metadata block every formulate-family arm writes."""
    confidence = payload.get("confidence", "")
    low_confidence = confidence == "LOW"
    tool_failed = tool_result is None
    variables = payload.get("variables", {}) or {}
    missing = payload.get("missing", []) or []
    metadata: Dict[str, Any] = {
        "icl_example_id": "",
        "gate_triggered": tool_failed,
        "adjudication_invoked": False,
        "retry_invoked": False,
        "selection_source": "tool_abstained" if tool_failed else "tool_computed",
        "candidate_predictions": "[]",
        "candidate_raw_predictions": "[]",
        "agreement_signal_triggered": False,
        "uncertainty_signal_triggered": low_confidence,
        "verifier_signal_triggered": tool_failed,
        "verifier_label": "tool_unavailable" if tool_failed else "",
        "verifier_rationale": tool_error if tool_failed else "formulate_solve",
        "verifier_risk_score": "1.00" if tool_failed else "0.00",
        "signal_count": int(low_confidence) + int(tool_failed),
        "escalation_tier": "abstain" if tool_failed else "tool_computed",
        "llm_call_count": llm_call_count,
        "prompt_token_proxy": prompt_tokens,
        "completion_token_proxy": completion_tokens,
        "primary_prompt_token_proxy": prompt_tokens,
        "primary_completion_token_proxy": completion_tokens,
        "primary_prompt_hash": stable_text_hash(prompt),
        "candidate_parse_count": int(bool(normalized_prediction)),
        "candidate_unique_count": int(bool(normalized_prediction)),
        "candidate_consensus_margin": int(bool(normalized_prediction)),
        "candidate_numeric_spread": "",
        "candidate_prompt_token_proxy": 0,
        "candidate_completion_token_proxy": 0,
        "candidate_prompt_hashes": "[]",
        "adjudication_prompt_token_proxy": 0,
        "adjudication_completion_token_proxy": 0,
        "adjudication_prompt_hash": "",
        "suppress_formula": True,
        "tool_fallback": "abstain",
        "open_book": False,
        "bodhi_tool_verified": False,
        "tool_supported": True,
        "tool_status": tool_status,
        "tool_error": tool_error,
        "tool_answer": tool_result.answer if tool_result is not None else "",
        "tool_rationale": tool_result.expression if tool_result is not None else "",
        "tool_variables_used": json.dumps(
            tool_result.variables_used if tool_result is not None else variables,
            ensure_ascii=True,
        ),
        "required_variable_names": "[]",
        "tool_extraction_max_tokens": max_tokens,
        "tool_extraction_max_case_words": max_case_words,
        "abstained": tool_failed,
        "bodhi_pass1_raw": raw,
        "bodhi_pass1_confidence": confidence,
        "bodhi_pass1_variable_count": len(variables),
        "bodhi_pass1_missing_count": len(missing),
        "bodhi_pass1_ambiguous_count": len(missing),
        "bodhi_pass1_prompt_token_proxy": prompt_tokens,
        "bodhi_pass1_completion_token_proxy": completion_tokens,
        "bodhi_pass1_prompt_hash": stable_text_hash(prompt),
        "formulate_calculation": payload.get("calculation", ""),
        "formulate_formula_text": payload.get("formula_text", ""),
        "formulate_expression_json": json.dumps(payload.get("expression"), ensure_ascii=True),
        "formulate_variables_json": json.dumps(variables, ensure_ascii=True),
        "formulate_missing_json": json.dumps(missing, ensure_ascii=True),
        "formulate_schema_valid": bool(payload.get("schema_valid")),
        "formulate_calculator_name_in_prompt": False,
        "formulate_repair_attempts_used": 0,
        "formulate_candidate_answers": "[]",
    }
    if extra:
        metadata.update(extra)
    return metadata


def _record_completion_telemetry(response: Any, telemetry: Optional[Dict[str, Any]]) -> None:
    """Persist finish_reason/usage fields #25 needs to discriminate a blank
    prediction caused by an exhausted completion budget (finish_reason
    "length", reasoning_tokens near the cap) from one where the model
    answered and the answer was lost downstream (finish_reason "stop").
    Nothing upstream of this reads these fields before #25, so this is a
    no-op unless a caller opts in by passing a dict."""
    if telemetry is None:
        return
    try:
        choice = response.choices[0]
        telemetry["finish_reason"] = getattr(choice, "finish_reason", "")
        usage = getattr(response, "usage", None)
        telemetry["completion_tokens"] = getattr(usage, "completion_tokens", "") if usage else ""
        details = getattr(usage, "completion_tokens_details", None) if usage else None
        telemetry["reasoning_tokens"] = getattr(details, "reasoning_tokens", "") if details else ""
    except (AttributeError, IndexError):  # pragma: no cover - defensive
        pass


def call_model(
    client: Any,
    model: str,
    prompt: str,
    retry_attempts: int,
    retry_delay: float,
    *,
    temperature: float,
    max_tokens: int,
    telemetry: Optional[Dict[str, Any]] = None,
) -> str:
    def _create_completion(*, use_max_completion_tokens: bool, include_temperature: bool):
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if include_temperature:
            kwargs["temperature"] = temperature
        if use_max_completion_tokens:
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens
        return client.chat.completions.create(**kwargs)

    use_gpt5_chat_shape = model.lower().startswith("gpt-5")
    last_error: Optional[Exception] = None
    empty_content_attempts = 0
    for attempt in range(retry_attempts):
        try:
            response = _create_completion(
                use_max_completion_tokens=use_gpt5_chat_shape,
                include_temperature=not use_gpt5_chat_shape,
            )
            _record_completion_telemetry(response, telemetry)
            return response.choices[0].message.content.strip()
        except Exception as exc:  # pragma: no cover - network behavior
            message = str(exc).lower()
            if "max_tokens" in message and "max_completion_tokens" in message:
                try:
                    response = _create_completion(
                        use_max_completion_tokens=True,
                        include_temperature=True,
                    )
                    _record_completion_telemetry(response, telemetry)
                    return response.choices[0].message.content.strip()
                except Exception as fallback_exc:  # pragma: no cover - network behavior
                    fallback_message = str(fallback_exc).lower()
                    if "temperature" in fallback_message and "unsupported" in fallback_message:
                        try:
                            response = _create_completion(
                                use_max_completion_tokens=True,
                                include_temperature=False,
                            )
                            _record_completion_telemetry(response, telemetry)
                            return response.choices[0].message.content.strip()
                        except Exception as no_temperature_exc:  # pragma: no cover
                            exc = no_temperature_exc
                    else:
                        exc = fallback_exc
            elif "temperature" in message and "unsupported" in message:
                try:
                    response = _create_completion(
                        use_max_completion_tokens=False,
                        include_temperature=False,
                    )
                    _record_completion_telemetry(response, telemetry)
                    return response.choices[0].message.content.strip()
                except Exception as no_temperature_exc:  # pragma: no cover
                    exc = no_temperature_exc
            if isinstance(exc, AttributeError) and "'NoneType' object has no attribute 'strip'" in str(exc):
                # the completion carried no final content (a reasoning model that spent its whole budget)
                empty_content_attempts += 1
            last_error = exc
            logger.warning(
                "MedCalc API call attempt %s/%s failed: %s",
                attempt + 1,
                retry_attempts,
                exc,
            )
            if attempt < retry_attempts - 1:
                time.sleep(retry_delay)
    assert last_error is not None
    if retry_attempts > 0 and empty_content_attempts == retry_attempts:
        # Every attempt returned a completion without content. Record an empty prediction (scored as wrong)
        # instead of raising, so one case cannot stop a run or be retried without bound.
        logger.warning("MedCalc API call returned no content on all %s attempts; recorded as an empty prediction", retry_attempts)
        return ""
    raise last_error


def score_prediction(
    *,
    raw_prediction: str,
    output_type: str,
    ground_truth_answer: str,
    lower_limit: str,
    upper_limit: str,
) -> ScoreResult:
    normalized_output_type = normalize_text(output_type)
    normalized_gt = normalize_text(ground_truth_answer)

    if normalized_output_type in NUMERIC_OUTPUT_TYPES:
        parsed_prediction = extract_answer_numeric(raw_prediction)
        if parsed_prediction is None:
            return ScoreResult(
                is_correct=False,
                scoring_mode="numeric_parse_failed",
                parsed_prediction="",
                normalized_prediction=normalize_text(raw_prediction),
                failure_reason="numeric_parse_failed",
            )

        parsed_prediction_text = canonicalize_decimal(parsed_prediction)
        lower_decimal = decimal_from_string(lower_limit)
        upper_decimal = decimal_from_string(upper_limit)

        if lower_decimal is not None and upper_decimal is not None:
            correct = lower_decimal <= parsed_prediction <= upper_decimal
            failure_reason = "" if correct else "outside_tolerance"
            return ScoreResult(
                is_correct=correct,
                scoring_mode="numeric_interval",
                parsed_prediction=parsed_prediction_text,
                normalized_prediction=parsed_prediction_text,
                failure_reason=failure_reason,
            )

        gt_decimal = decimal_from_string(ground_truth_answer)
        if gt_decimal is not None:
            gt_text = canonicalize_decimal(gt_decimal)
            correct = parsed_prediction_text == gt_text
            return ScoreResult(
                is_correct=correct,
                scoring_mode="numeric_exact",
                parsed_prediction=parsed_prediction_text,
                normalized_prediction=parsed_prediction_text,
                failure_reason="" if correct else "numeric_mismatch",
            )

    if normalized_output_type == DATE_OUTPUT_TYPE:
        normalized_prediction = normalize_date_like(extract_answer_segment(raw_prediction))
        normalized_target = normalize_date_like(ground_truth_answer)
        correct = normalized_prediction == normalized_target
        return ScoreResult(
            is_correct=correct,
            scoring_mode="date_exact",
            parsed_prediction=normalized_prediction,
            normalized_prediction=normalized_prediction,
            failure_reason="" if correct else "date_mismatch",
        )

    normalized_prediction = normalize_text(extract_answer_segment(raw_prediction))
    correct = normalized_prediction == normalized_gt
    return ScoreResult(
        is_correct=correct,
        scoring_mode="normalized_exact",
        parsed_prediction=normalized_prediction,
        normalized_prediction=normalized_prediction,
        failure_reason="" if correct else "text_mismatch",
    )


def build_results_dir(
    output_root: str,
    split: str,
    provider: str,
    method: str,
    model: str,
    sample_size: int,
    seed: int,
) -> Path:
    sample_label = "all" if sample_size <= 0 else f"n{sample_size}_seed{seed}"
    return (
        Path(output_root)
        / normalize_split_name(split)
        / provider
        / "free_text"
        / method
        / slugify_model(model)
        / sample_label
    )


BLANK_PREDICTION_WARN_RATE = 0.05


def _is_truthy_abstained(value: Any) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "1.0", "yes"}


def warn_if_predictions_look_truncated(
    results_df: pd.DataFrame,
    *,
    model: str,
    method: str,
    max_tokens: int,
    tool_program_max_tokens: Optional[int] = None,
) -> Optional[str]:
    """Warn loudly when a run produced an implausible number of empty predictions.

    A run can complete with exit status 0, a full 1,100-row CSV, and a summary
    report, and still be worthless. On gpt-5-nano this happened repeatedly: the
    reasoning models bill their hidden reasoning against `max_completion_tokens`,
    so the default budget of 192 is consumed before any visible answer is emitted.
    The observed damage was 9 to 16 percent empty predictions on every
    chain-of-thought condition, and one `one_shot_cot` seed at 100 percent empty
    and 0.00 percent accuracy that was then averaged into a reported
    per-condition mean. The conditions launched with `--max-tokens 4096` sit at
    0.5 to 1.7 percent, which is what a healthy run looks like.

    Nothing in the pipeline noticed, because an empty prediction scores as an
    ordinary wrong answer. This makes it visible at the point of the run instead.
    Returns the message it logged, or None if the run looks fine.
    """
    if results_df.empty:
        return None
    predictions = results_df.get("raw_prediction")
    if predictions is None:
        return None
    abstained_col = results_df.get("abstained")
    if abstained_col is not None:
        active = ~abstained_col.map(_is_truthy_abstained).astype(bool)
        predictions = predictions.loc[active]
    if predictions.empty:
        return None
    blank = predictions.isna() | (predictions.astype(str).str.strip() == "")
    blank_rate = float(blank.mean())
    if blank_rate < BLANK_PREDICTION_WARN_RATE:
        return None
    if method in TOOL_PROGRAM_SOLVE_METHODS:
        effective_budget = (
            tool_program_max_tokens
            if tool_program_max_tokens is not None
            else max_tokens
        )
        budget_field = f"tool_program_max_tokens={effective_budget}"
        budget_flag = "--tool-program-max-tokens"
    else:
        budget_field = f"max_tokens={max_tokens}"
        budget_flag = "--max-tokens"
    message = (
        f"{blank_rate:.1%} of predictions are empty ({int(blank.sum())} of "
        f"{len(predictions)}) for model={model} method={method} "
        f"{budget_field}. This usually means the completion budget was "
        f"exhausted before a visible answer was produced; on reasoning models "
        f"such as gpt-5 the hidden reasoning tokens count against "
        f"max_completion_tokens. Re-run with a larger {budget_flag} (4096 is what "
        f"the healthy runs in this repo use) before quoting any number from it."
    )
    logger.warning("SUSPECT RUN: %s", message)
    return message


def create_summary_report(
    results_df: pd.DataFrame,
    *,
    split: str,
    provider: str,
    model: str,
    method: str,
    runtime_seconds: float,
) -> Dict[str, Any]:
    n_cases = len(results_df)
    accuracy = float(results_df["is_correct"].mean()) if n_cases else 0.0
    blank_prediction_rate = (
        float(
            (
                results_df["raw_prediction"].isna()
                | (results_df["raw_prediction"].astype(str).str.strip() == "")
            ).mean()
        )
        if "raw_prediction" in results_df.columns and n_cases
        else None
    )
    numeric_rows = results_df["output_type"].isin(sorted(NUMERIC_OUTPUT_TYPES))
    numeric_parse_rate = (
        float((results_df.loc[numeric_rows, "parsed_prediction"] != "").mean())
        if numeric_rows.any()
        else None
    )
    accuracy_by_type = {
        output_type: float(group["is_correct"].mean())
        for output_type, group in results_df.groupby("output_type", dropna=False)
    }
    scoring_mode_counts = {
        str(mode): int(count)
        for mode, count in results_df["scoring_mode"].value_counts(dropna=False).items()
    }
    failure_reason_counts = {
        str(reason): int(count)
        for reason, count in results_df["failure_reason"].value_counts(dropna=False).items()
        if str(reason)
    }
    selection_source_counts = {
        str(source): int(count)
        for source, count in results_df["selection_source"].value_counts(dropna=False).items()
        if str(source)
    } if "selection_source" in results_df.columns else {}
    gate_trigger_rate = (
        float(results_df["selective_gate_triggered"].astype(bool).mean())
        if "selective_gate_triggered" in results_df.columns and n_cases
        else None
    )
    average_call_count = (
        float(pd.to_numeric(results_df["llm_call_count"], errors="coerce").mean())
        if "llm_call_count" in results_df.columns and n_cases
        else None
    )
    average_prompt_token_proxy = (
        float(pd.to_numeric(results_df["prompt_token_proxy"], errors="coerce").mean())
        if "prompt_token_proxy" in results_df.columns and n_cases
        else None
    )
    average_completion_token_proxy = (
        float(pd.to_numeric(results_df["completion_token_proxy"], errors="coerce").mean())
        if "completion_token_proxy" in results_df.columns and n_cases
        else None
    )
    tool_computed_rate = (
        float((results_df["tool_status"].astype(str) == TOOL_STATUS_COMPUTED).mean())
        if "tool_status" in results_df.columns and n_cases
        else (
            float((results_df["selection_source"] == "tool_computed").mean())
            if "selection_source" in results_df.columns and n_cases
            else None
        )
    )
    router_disagreement_rate = (
        float(results_df["router_disagreement_triggered"].astype(bool).mean())
        if "router_disagreement_triggered" in results_df.columns and n_cases
        else None
    )
    router_delegation_rate = (
        float(results_df["routed_to_tool"].astype(bool).mean())
        if "routed_to_tool" in results_df.columns and n_cases
        else None
    )
    tool_fallback_rate = (
        float(results_df["selection_source"].astype(str).str.startswith("tool_fallback").mean())
        if "selection_source" in results_df.columns and n_cases
        else None
    )
    accuracy_by_selection_source = (
        {
            str(source): float(group["is_correct"].mean())
            for source, group in results_df.groupby("selection_source", dropna=False)
            if str(source)
        }
        if "selection_source" in results_df.columns
        else {}
    )
    accuracy_by_category = (
        {
            str(category): float(group["is_correct"].mean())
            for category, group in results_df.groupby("category", dropna=False)
            if str(category)
        }
        if "category" in results_df.columns
        else {}
    )
    accuracy_by_note_type = (
        {
            str(note_type): float(group["is_correct"].mean())
            for note_type, group in results_df.groupby("note_type", dropna=False)
            if str(note_type)
        }
        if "note_type" in results_df.columns
        else {}
    )
    accuracy_by_calculator = (
        {
            str(calculator): float(group["is_correct"].mean())
            for calculator, group in results_df.groupby("calculator_name", dropna=False)
            if str(calculator)
        }
        if "calculator_name" in results_df.columns
        else {}
    )

    return {
        "timestamp": datetime.now().isoformat(),
        "n_cases": n_cases,
        "split": split,
        "provider": provider,
        "model": model,
        "method": method,
        "metrics": {
            "accuracy": accuracy,
            "numeric_parse_rate": numeric_parse_rate,
            # Empty-prediction rate, so a truncated run is auditable from the
            # summary alone. See warn_if_predictions_look_truncated: an empty
            # prediction scores as an ordinary wrong answer, so without this a
            # run gutted by the completion budget is indistinguishable from a
            # model that simply performed badly.
            "blank_prediction_rate": blank_prediction_rate,
            "accuracy_by_output_type": accuracy_by_type,
            "scoring_mode_counts": scoring_mode_counts,
            "failure_reason_counts": failure_reason_counts,
            "selection_source_counts": selection_source_counts,
            "gate_trigger_rate": gate_trigger_rate,
            "average_call_count": average_call_count,
            "average_prompt_token_proxy": average_prompt_token_proxy,
            "average_completion_token_proxy": average_completion_token_proxy,
            "tool_computed_rate": tool_computed_rate,
            "tool_fallback_rate": tool_fallback_rate,
            "router_disagreement_rate": router_disagreement_rate,
            "router_delegation_rate": router_delegation_rate,
            "accuracy_by_selection_source": accuracy_by_selection_source,
            "accuracy_by_category": accuracy_by_category,
            "accuracy_by_note_type": accuracy_by_note_type,
            "accuracy_by_calculator": accuracy_by_calculator,
        },
        "runtime_seconds": runtime_seconds,
    }


def select_icl_example(
    examples: Sequence[Dict[str, Any]],
    *,
    example_id: Optional[str],
    seed: int,
    exclude_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    excluded = {str(example_id_value) for example_id_value in (exclude_ids or [])}
    eligible_examples = [
        example for example in examples if str(example.get("id", "")) not in excluded
    ]
    if not eligible_examples:
        raise ValueError("No one-shot examples available")
    if example_id:
        for example in eligible_examples:
            if str(example.get("id")) == example_id:
                return example
        raise ValueError(
            f"Unknown or excluded ICL example id '{example_id}'"
        )
    rng = random.Random(seed)
    return eligible_examples[rng.randrange(len(eligible_examples))]


def build_candidate_counter(candidates: Sequence[ParsedCandidate]) -> Counter[str]:
    return Counter(
        candidate.normalized_prediction
        for candidate in candidates
        if candidate.normalized_prediction
    )


def choose_consensus_candidate(candidates: Sequence[ParsedCandidate]) -> Optional[ParsedCandidate]:
    counts = build_candidate_counter(candidates)
    if not counts:
        return None
    top_prediction, top_count = counts.most_common(1)[0]
    if top_count < 2:
        return None
    for candidate in candidates:
        if candidate.normalized_prediction == top_prediction:
            return candidate
    return None


def summarize_candidate_consensus(candidates: Sequence[ParsedCandidate]) -> Dict[str, Any]:
    parsed_predictions = [
        candidate.normalized_prediction
        for candidate in candidates
        if candidate.normalized_prediction
    ]
    counts = Counter(parsed_predictions)
    top_count = counts.most_common(1)[0][1] if counts else 0
    second_count = counts.most_common(2)[1][1] if len(counts) > 1 else 0
    numeric_values = [
        decimal_from_string(prediction)
        for prediction in parsed_predictions
    ]
    numeric_values = [value for value in numeric_values if value is not None]
    numeric_spread = ""
    if len(numeric_values) >= 2:
        numeric_spread = canonicalize_decimal(max(numeric_values) - min(numeric_values))
    return {
        "candidate_parse_count": len(parsed_predictions),
        "candidate_unique_count": len(counts),
        "candidate_consensus_margin": top_count - second_count,
        "candidate_numeric_spread": numeric_spread,
    }


def candidate_agreement_signal(candidates: Sequence[ParsedCandidate]) -> bool:
    if len(candidates) < 2:
        return False
    counts = build_candidate_counter(candidates)
    if not counts:
        return True
    top_prediction, top_count = counts.most_common(1)[0]
    if top_count < 2:
        return True
    if any(not candidate.normalized_prediction for candidate in candidates):
        return True
    non_empty = [candidate.normalized_prediction for candidate in candidates if candidate.normalized_prediction]
    return any(prediction != top_prediction for prediction in non_empty)


def has_uncertainty_signal(raw_prediction: str) -> bool:
    stripped = str(raw_prediction).strip()
    if not stripped:
        return True
    if not re.search(r"(?im)^\s*final answer\s*[:=-]", stripped):
        return True
    answer_portion = str(extract_answer_segment(stripped)).lower()
    return any(re.search(pattern, answer_portion) for pattern in UNCERTAINTY_HEDGE_PATTERNS)


def estimate_text_tokens(text: str) -> int:
    """Cheap provider-independent proxy for token telemetry."""
    return max(1, len(str(text).split())) if str(text).strip() else 0


def stable_text_hash(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def detect_selective_gate_risk(
    *,
    raw_prediction: str,
    parsed: ParsedCandidate,
    output_type: str,
    risk_policy: str,
) -> str:
    stripped = str(raw_prediction).strip()
    if not stripped:
        return "empty_prediction"

    normalized_output_type = normalize_text(output_type)
    answer_segment = extract_answer_segment(stripped)
    normalized_answer = normalize_text(answer_segment)
    if any(re.search(pattern, normalized_answer) for pattern in UNCERTAINTY_HEDGE_PATTERNS):
        return "uncertain_answer"

    if normalized_output_type in NUMERIC_OUTPUT_TYPES:
        if not parsed.normalized_prediction:
            return "numeric_parse_failed"
        numeric_candidates = extract_numeric_candidates(answer_segment)
        if len(numeric_candidates) > 1:
            return "ambiguous_numeric_answer_segment"
        if risk_policy == "strict":
            raw_numeric_candidates = extract_numeric_candidates(stripped)
            if len(raw_numeric_candidates) > 1 and not re.search(
                r"(?im)^\s*final answer\s*[:=-]",
                stripped,
            ):
                return "strict_multiple_numeric_values_without_final_answer"
        return ""

    if normalized_output_type == DATE_OUTPUT_TYPE:
        if not parsed.normalized_prediction:
            return "date_parse_failed"
        if pd.isna(pd.to_datetime(answer_segment, errors="coerce")):
            return "date_parse_uncertain"
        return ""

    if not parsed.normalized_prediction:
        return "text_parse_failed"
    return ""


def build_selective_revision_prompt(
    *,
    case_text: str,
    question: str,
    output_type: str,
    relevant_entities: str,
    max_case_words: int,
    primary_answer: str,
    primary_parsed_answer: str,
    risk_reason: str,
) -> str:
    case_block = format_case_block(
        case_text=case_text,
        question=question,
        relevant_entities=relevant_entities,
        max_case_words=max_case_words,
    )
    instruction = build_base_instruction("direct", output_type)
    parsed_summary = primary_parsed_answer or "[unparsed]"
    return (
        f"{instruction}\n\n"
        f"{case_block}\n\n"
        "Review the draft answer because an automatic gate found a possible issue.\n"
        f"Gate reason: {risk_reason}\n"
        f"Draft answer: {primary_answer}\n"
        f"Parsed draft answer: {parsed_summary}\n\n"
        "Return only the corrected final answer.\n\n"
        "Final answer:"
    )


def build_verifier_prompt(
    *,
    case_text: str,
    question: str,
    relevant_entities: str,
    proposed_answer: str,
    max_case_words: int,
) -> str:
    case_block = format_case_block(
        case_text=case_text,
        question=question,
        relevant_entities=relevant_entities,
        max_case_words=max_case_words,
    )
    return (
        "You are verifying whether a proposed answer to a medical calculator question is supported "
        "by the patient note.\n"
        "Respond in exactly three lines:\n"
        "Label: supported|unsupported|insufficient_information\n"
        "Risk: <number between 0 and 1>\n"
        "Rationale: <one short sentence>\n\n"
        f"{case_block}\n\n"
        f"Proposed answer:\n{proposed_answer}"
    )


def parse_verifier_output(raw_output: str, risk_threshold: float) -> VerifierResult:
    stripped = str(raw_output).strip()
    label_match = re.search(
        r"(?im)^\s*label\s*:\s*(supported|unsupported|insufficient_information)\b",
        stripped,
    )
    risk_match = re.search(r"(?im)^\s*risk\s*:\s*([01](?:\.\d+)?)\b", stripped)
    rationale_match = re.search(r"(?im)^\s*rationale\s*:\s*(.+)$", stripped)

    label = label_match.group(1).lower() if label_match else ""
    if not label:
        lowered = stripped.lower()
        if "unsupported" in lowered:
            label = "unsupported"
        elif "insufficient_information" in lowered or "insufficient information" in lowered:
            label = "insufficient_information"
        elif "supported" in lowered:
            label = "supported"
        else:
            label = "insufficient_information"

    risk_score = 1.0
    if risk_match:
        try:
            risk_score = max(0.0, min(1.0, float(risk_match.group(1))))
        except ValueError:
            risk_score = 1.0
    else:
        if label == "supported":
            risk_score = 0.0
        elif label == "unsupported":
            risk_score = 1.0
        else:
            risk_score = 0.75

    rationale = rationale_match.group(1).strip() if rationale_match else stripped.splitlines()[0].strip()
    signal_triggered = label != "supported" or risk_score >= risk_threshold
    return VerifierResult(
        label=label,
        risk_score=risk_score,
        rationale=rationale,
        signal_triggered=signal_triggered,
    )


def build_guided_retry_prompt(
    *,
    case_text: str,
    question: str,
    output_type: str,
    relevant_entities: str,
    max_case_words: int,
    baseline_answer: str,
    verifier_result: Optional[VerifierResult],
    candidates: Sequence[ParsedCandidate],
    base_method: str = "zero_shot_cot",
    icl_example: Optional[Dict[str, Any]] = None,
    one_shot_case_words: int = 120,
) -> str:
    candidate_summary = ", ".join(
        candidate.normalized_prediction for candidate in candidates if candidate.normalized_prediction
    ) or "No stable parsed candidates."
    verifier_summary = (
        f"Verifier label: {verifier_result.label}. Risk: {verifier_result.risk_score:.2f}. "
        f"Rationale: {verifier_result.rationale}"
        if verifier_result is not None
        else "Verifier feedback unavailable."
    )
    prompt_prefix = build_prompt(
        method=base_method,
        case_text=case_text,
        question=question,
        output_type=output_type,
        relevant_entities=relevant_entities,
        max_case_words=max_case_words,
        icl_example=icl_example,
        one_shot_case_words=one_shot_case_words,
    )
    prompt_prefix = re.sub(r"\n+Reasoning:\s*$", "", prompt_prefix).rstrip()
    return (
        f"{prompt_prefix}\n\n"
        "Revise the answer carefully using the verifier feedback and candidate disagreement summary.\n"
        f"Current draft:\n{baseline_answer}\n\n"
        f"Candidate summary:\n{candidate_summary}\n\n"
        f"{verifier_summary}\n\n"
        "Reasoning:\n"
    )


def build_adjudication_prompt(
    *,
    case_text: str,
    question: str,
    output_type: str,
    relevant_entities: str,
    max_case_words: int,
    candidates: Sequence[ParsedCandidate],
    calculator_name: str = "",
    category: str = "",
) -> str:
    case_block = format_semantic_gate_case_block(
        case_text=case_text,
        question=question,
        relevant_entities=relevant_entities,
        max_case_words=max_case_words,
    )
    metadata_lines = []
    if str(calculator_name).strip():
        metadata_lines.append(f"Calculator: {calculator_name}")
    if str(category).strip():
        metadata_lines.append(f"Category: {category}")
    metadata_block = "\n".join(metadata_lines)
    if metadata_block:
        metadata_block += "\n\n"
    candidate_lines = []
    for index, candidate in enumerate(candidates, start=1):
        parsed_answer = candidate.normalized_prediction or "[unparsed]"
        raw_excerpt = truncate_words(candidate.raw_prediction, 32)
        candidate_lines.append(f"Candidate {index} parsed answer: {parsed_answer}")
        candidate_lines.append(f"Candidate {index} raw excerpt: {raw_excerpt}")
    candidate_block = "\n".join(candidate_lines)
    instruction = build_base_instruction("direct", output_type)
    return (
        "You are adjudicating multiple candidate answers to the same medical calculator question.\n"
        "Choose the single best final answer grounded in the case facts and candidate outputs.\n"
        f"{instruction}\n\n"
        f"{metadata_block}"
        f"{case_block}\n\n"
        f"Candidate answers:\n{candidate_block}\n\n"
        "Final answer:"
    )


def build_uncertainty_adjudication_prompt(
    *,
    case_text: str,
    question: str,
    output_type: str,
    relevant_entities: str,
    max_case_words: int,
    baseline_answer: str,
    candidates: Sequence[ParsedCandidate],
    verifier_result: Optional[VerifierResult],
    uncertainty_triggered: bool,
) -> str:
    case_block = format_case_block(
        case_text=case_text,
        question=question,
        relevant_entities=relevant_entities,
        max_case_words=max_case_words,
    )
    candidate_lines = []
    for index, candidate in enumerate(candidates, start=1):
        candidate_lines.append(f"Candidate {index}: {candidate.raw_prediction}")
        candidate_lines.append(
            f"Parsed answer {index}: {candidate.normalized_prediction or '[unparsed]'}"
        )
    verifier_block = (
        f"Verifier label: {verifier_result.label}\n"
        f"Verifier risk: {verifier_result.risk_score:.2f}\n"
        f"Verifier rationale: {verifier_result.rationale}"
        if verifier_result is not None
        else "Verifier feedback unavailable."
    )
    instruction = build_base_instruction("direct", output_type)
    return (
        "You are adjudicating a medical calculator answer after multiple instability signals fired.\n"
        "Choose the single best final answer grounded only in the case facts.\n"
        f"{instruction}\n\n"
        f"{case_block}\n\n"
        f"Baseline answer:\n{baseline_answer}\n\n"
        f"Candidate answers:\n{chr(10).join(candidate_lines)}\n\n"
        f"{verifier_block}\n\n"
        f"Uncertainty triggered: {'yes' if uncertainty_triggered else 'no'}\n\n"
        "Final answer:"
    )


def execute_method(
    *,
    client: Any,
    model: str,
    row: Dict[str, Any],
    args: argparse.Namespace,
    icl_examples: Optional[Sequence[Dict[str, Any]]],
) -> MethodExecutionResult:
    icl_example: Optional[Dict[str, Any]] = None
    entity_mode = getattr(args, "entity_mode", "gold")
    if (
        args.method
        in TOOL_EXTRACT_SOLVE_METHODS
        | TOOL_ROUTER_METHODS
        | TOOL_FORMULATE_SOLVE_METHODS
        | TOOL_FORMULATE_VOTE_METHODS
        | TOOL_FORMULATE_REPAIR_METHODS
        | TOOL_PROGRAM_SOLVE_METHODS
    ):
        entity_mode = "none"
    if args.method in TOOL_PROGRAM_SOLVE_METHODS and (
        getattr(args, "program_open_book", False)
        or getattr(args, "program_entities_given", False)
    ):
        entity_mode = "gold"  # open-book or entities-only program arm gets A3's inputs
    if entity_mode not in {"gold", "none"}:
        raise ValueError(f"unsupported entity mode: {entity_mode}")
    relevant_entities = (
        str(row.get("relevant_entities", "")) if entity_mode == "gold" else ""
    )
    suppress_formula = bool(getattr(args, "suppress_formula", False))
    tool_fallback = getattr(args, "tool_fallback", "llm")
    if tool_fallback not in {"llm", "abstain"}:
        raise ValueError(f"unsupported tool fallback: {tool_fallback}")
    bodhi_base_method = UNCERTAINTY_WRAPPER_BASE_METHODS.get(args.method, "")
    if (
        args.method == "one_shot_cot"
        or bodhi_base_method == "one_shot_cot"
        or args.method == "medcalc_one_shot_self_consistency"
        or args.method in TOOL_ROUTER_METHODS
    ):
        if not icl_examples:
            raise ValueError(f"{args.method} requires a one-shot example pool")
        icl_example = select_icl_example(
            icl_examples,
            example_id=args.icl_example_id,
            seed=args.icl_seed,
            exclude_ids=[str(row["id"])],
        )
        if entity_mode == "none":
            icl_example = {**icl_example, "relevant_entities": ""}

    # medcalc_one_shot_self_consistency reuses the plain one_shot_cot prompt
    # (not its own method-specific branch in build_prompt).
    prompt_build_method = (
        "one_shot_cot"
        if args.method == "medcalc_one_shot_self_consistency"
        or args.method in TOOL_ROUTER_METHODS
        else args.method
    )
    prompt = build_prompt(
        method=prompt_build_method,
        case_text=str(row["case_text"]),
        question=str(row["question"]),
        output_type=str(row["output_type"]),
        relevant_entities=relevant_entities,
        max_case_words=args.max_case_words,
        icl_example=icl_example,
        one_shot_case_words=getattr(args, "one_shot_case_words", 120),
    )

    # --- cost-matched self-consistency baselines (Phase 1 rebuttal) ---
    # N-candidate majority vote over a FIXED prompt, no verifier/gate/
    # escalation, isolates the effect of extra LLM calls (self-consistency)
    # from BODHI-OS's composite risk gate, at equal llm_call_count.
    if args.method in SELF_CONSISTENCY_METHODS:
        if args.method == "medcalc_open_book_self_consistency":
            candidate_prompt = build_open_book_prompt(
                case_text=str(row["case_text"]),
                question=str(row["question"]),
                output_type=str(row["output_type"]),
                relevant_entities=relevant_entities,
                max_case_words=args.max_case_words,
                calculator_name=str(row.get("calculator_name", "")),
                suppress_formula=suppress_formula,
            )
        else:
            candidate_prompt = prompt

        sc_candidates: List[ParsedCandidate] = []
        sc_prompt_token_proxy = 0
        sc_completion_token_proxy = 0
        sc_prompt_hashes: List[str] = []
        for _ in range(max(args.num_candidates, 1)):
            sc_prompt_token_proxy += estimate_text_tokens(candidate_prompt)
            sc_prompt_hashes.append(stable_text_hash(candidate_prompt))
            raw_prediction = call_model(
                client=client,
                model=model,
                prompt=candidate_prompt,
                retry_attempts=args.retry_attempts,
                retry_delay=args.retry_delay,
                temperature=args.candidate_temperature,
                max_tokens=args.max_tokens,
            )
            sc_completion_token_proxy += estimate_text_tokens(raw_prediction)
            sc_candidates.append(
                parse_candidate_prediction(raw_prediction, str(row["output_type"]))
            )

        sc_consensus = choose_consensus_candidate(sc_candidates)
        sc_summary = summarize_candidate_consensus(sc_candidates)
        selected = sc_consensus if sc_consensus is not None else sc_candidates[0]
        sc_metadata = {
            "icl_example_id": icl_example["id"] if icl_example else "",
            "gate_triggered": False,
            "adjudication_invoked": False,
            "retry_invoked": False,
            "selection_source": (
                "candidate_consensus" if sc_consensus is not None else "candidate_no_majority"
            ),
            "candidate_predictions": json.dumps(
                [c.normalized_prediction for c in sc_candidates], ensure_ascii=True
            ),
            "candidate_raw_predictions": json.dumps(
                [c.raw_prediction for c in sc_candidates], ensure_ascii=True
            ),
            "agreement_signal_triggered": False,
            "uncertainty_signal_triggered": False,
            "verifier_signal_triggered": False,
            "verifier_label": "",
            "verifier_rationale": "",
            "verifier_risk_score": "",
            "signal_count": 0,
            "escalation_tier": "stable",
            "llm_call_count": max(args.num_candidates, 1),
            "prompt_token_proxy": sc_prompt_token_proxy,
            "completion_token_proxy": sc_completion_token_proxy,
            "primary_prompt_token_proxy": sc_prompt_token_proxy,
            "primary_completion_token_proxy": sc_completion_token_proxy,
            "primary_prompt_hash": stable_text_hash(candidate_prompt),
            "candidate_prompt_token_proxy": sc_prompt_token_proxy,
            "candidate_completion_token_proxy": sc_completion_token_proxy,
            "candidate_prompt_hashes": json.dumps(sc_prompt_hashes, ensure_ascii=True),
            "adjudication_prompt_token_proxy": 0,
            "adjudication_completion_token_proxy": 0,
            "adjudication_prompt_hash": "",
            "open_book": args.method == "medcalc_open_book_self_consistency",
        }
        sc_metadata.update(sc_summary)
        return MethodExecutionResult(
            raw_prediction=selected.raw_prediction,
            parsed_prediction=selected.parsed_prediction,
            normalized_prediction=selected.normalized_prediction,
            metadata=sc_metadata,
        )

    # --- medcalc_tool_router ---
    # Run an entity-free one-shot majority-vote path first. Delegate one
    # additional extraction call to A5 only when candidates disagree and a
    # deterministic calculator exists.
    if args.method in TOOL_ROUTER_METHODS:
        candidate_count = max(args.num_candidates, 1)
        candidates: List[ParsedCandidate] = []
        candidate_prompt_tokens = 0
        candidate_completion_tokens = 0
        candidate_prompt_hashes: List[str] = []
        for _ in range(candidate_count):
            candidate_prompt_tokens += estimate_text_tokens(prompt)
            candidate_prompt_hashes.append(stable_text_hash(prompt))
            raw_candidate = call_model(
                client=client,
                model=model,
                prompt=prompt,
                retry_attempts=args.retry_attempts,
                retry_delay=args.retry_delay,
                temperature=args.candidate_temperature,
                max_tokens=args.max_tokens,
            )
            candidate_completion_tokens += estimate_text_tokens(raw_candidate)
            candidates.append(
                parse_candidate_prediction(raw_candidate, str(row["output_type"]))
            )

        consensus = choose_consensus_candidate(candidates)
        consensus_summary = summarize_candidate_consensus(candidates)
        selected = consensus if consensus is not None else candidates[0]
        disagreement_triggered = candidate_agreement_signal(candidates)
        calculator_name = str(row.get("calculator_name", ""))
        tool_supported = has_tool_calculator(calculator_name)
        routed_to_tool = disagreement_triggered and tool_supported

        common_metadata = {
            "icl_example_id": icl_example["id"] if icl_example else "",
            "candidate_predictions": json.dumps(
                [candidate.normalized_prediction for candidate in candidates],
                ensure_ascii=True,
            ),
            "candidate_raw_predictions": json.dumps(
                [candidate.raw_prediction for candidate in candidates],
                ensure_ascii=True,
            ),
            "agreement_signal_triggered": disagreement_triggered,
            "candidate_prompt_token_proxy": candidate_prompt_tokens,
            "candidate_completion_token_proxy": candidate_completion_tokens,
            "candidate_prompt_hashes": json.dumps(
                candidate_prompt_hashes,
                ensure_ascii=True,
            ),
            "router_disagreement_triggered": disagreement_triggered,
            "routed_to_tool": routed_to_tool,
            "entity_mode": "none",
            "suppress_formula": True,
            "tool_fallback": "abstain",
        }
        common_metadata.update(consensus_summary)

        if routed_to_tool:
            tool_args = argparse.Namespace(**vars(args))
            tool_args.method = "medcalc_tool_extract_solve"
            delegated = execute_method(
                client=client,
                model=model,
                row=row,
                args=tool_args,
                icl_examples=None,
            )
            metadata = dict(delegated.metadata)
            metadata.update(common_metadata)
            metadata.update(
                {
                    "gate_triggered": True,
                    "selection_source": (
                        "router_tool_computed"
                        if not delegated.metadata.get("abstained")
                        else "router_tool_abstained"
                    ),
                    "llm_call_count": (
                        candidate_count
                        + int(delegated.metadata.get("llm_call_count", 0))
                    ),
                    "prompt_token_proxy": (
                        candidate_prompt_tokens
                        + int(delegated.metadata.get("prompt_token_proxy", 0))
                    ),
                    "completion_token_proxy": (
                        candidate_completion_tokens
                        + int(delegated.metadata.get("completion_token_proxy", 0))
                    ),
                    "primary_prompt_token_proxy": candidate_prompt_tokens,
                    "primary_completion_token_proxy": candidate_completion_tokens,
                    "primary_prompt_hash": stable_text_hash(prompt),
                }
            )
            return MethodExecutionResult(
                raw_prediction=delegated.raw_prediction,
                parsed_prediction=delegated.parsed_prediction,
                normalized_prediction=delegated.normalized_prediction,
                metadata=metadata,
            )

        selection_source = (
            "router_native_consensus"
            if not disagreement_triggered
            else (
                "router_native_tool_unsupported"
                if consensus is not None
                else "router_native_tool_unsupported_no_majority"
            )
        )
        metadata = {
            **common_metadata,
            "gate_triggered": disagreement_triggered,
            "adjudication_invoked": False,
            "retry_invoked": False,
            "selection_source": selection_source,
            "uncertainty_signal_triggered": False,
            "verifier_signal_triggered": False,
            "verifier_label": "",
            "verifier_rationale": "",
            "verifier_risk_score": "",
            "signal_count": int(disagreement_triggered),
            "escalation_tier": "native",
            "llm_call_count": candidate_count,
            "prompt_token_proxy": candidate_prompt_tokens,
            "completion_token_proxy": candidate_completion_tokens,
            "primary_prompt_token_proxy": candidate_prompt_tokens,
            "primary_completion_token_proxy": candidate_completion_tokens,
            "primary_prompt_hash": stable_text_hash(prompt),
            "adjudication_prompt_token_proxy": 0,
            "adjudication_completion_token_proxy": 0,
            "adjudication_prompt_hash": "",
            "open_book": False,
            "bodhi_tool_verified": False,
            "tool_supported": tool_supported,
            "tool_status": (
                "not_routed"
                if not disagreement_triggered
                else "unsupported"
            ),
            "tool_error": "",
            "tool_answer": "",
            "tool_rationale": "",
            "tool_variables_used": "{}",
            "required_variable_names": json.dumps(
                required_variable_names(calculator_name),
                ensure_ascii=True,
            ),
            "abstained": False,
        }
        return MethodExecutionResult(
            raw_prediction=selected.raw_prediction,
            parsed_prediction=selected.parsed_prediction,
            normalized_prediction=selected.normalized_prediction,
            metadata=metadata,
        )

    # --- medcalc_open_book ---
    if args.method in OPEN_BOOK_METHODS:
        open_book_prompt = build_open_book_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            output_type=str(row["output_type"]),
            relevant_entities=relevant_entities,
            max_case_words=args.max_case_words,
            calculator_name=str(row.get("calculator_name", "")),
            suppress_formula=suppress_formula,
            formula_mode=getattr(args, "formula_mode", "correct"),
            formula_mapping_seed=getattr(args, "formula_mapping_seed", 0),
        )
        telemetry: Dict[str, Any] = {}
        raw_prediction = call_model(
            client=client,
            model=model,
            prompt=open_book_prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=args.max_tokens,
            telemetry=telemetry,
        )
        parsed = parse_candidate_prediction(raw_prediction, str(row["output_type"]))
        prompt_token_proxy = estimate_text_tokens(open_book_prompt)
        completion_token_proxy = estimate_text_tokens(raw_prediction)
        return MethodExecutionResult(
            raw_prediction=raw_prediction,
            parsed_prediction=parsed.parsed_prediction,
            normalized_prediction=parsed.normalized_prediction,
            metadata={
                **formula_provenance(
                    str(row.get("calculator_name", "")),
                    suppress_formula=suppress_formula,
                    formula_mode=getattr(args, "formula_mode", "correct"),
                    formula_mapping_seed=getattr(args, "formula_mapping_seed", 0),
                ),
                "icl_example_id": "",
                "gate_triggered": False,
                "adjudication_invoked": False,
                "retry_invoked": False,
                "selection_source": "single_pass",
                "candidate_predictions": "[]",
                "candidate_raw_predictions": "[]",
                "agreement_signal_triggered": False,
                "uncertainty_signal_triggered": False,
                "verifier_signal_triggered": False,
                "verifier_label": "",
                "verifier_rationale": "",
                "verifier_risk_score": "",
                "signal_count": 0,
                "escalation_tier": "stable",
                "llm_call_count": 1,
                "prompt_token_proxy": prompt_token_proxy,
                "completion_token_proxy": completion_token_proxy,
                "primary_prompt_token_proxy": prompt_token_proxy,
                "primary_completion_token_proxy": completion_token_proxy,
                "primary_prompt_hash": stable_text_hash(open_book_prompt),
                "candidate_parse_count": 1 if parsed.normalized_prediction else 0,
                "candidate_unique_count": 1 if parsed.normalized_prediction else 0,
                "candidate_consensus_margin": 1 if parsed.normalized_prediction else 0,
                "candidate_numeric_spread": "",
                "candidate_prompt_token_proxy": 0,
                "candidate_completion_token_proxy": 0,
                "candidate_prompt_hashes": "[]",
                "adjudication_prompt_token_proxy": 0,
                "adjudication_completion_token_proxy": 0,
                "adjudication_prompt_hash": "",
                "open_book": True,
                "finish_reason": telemetry.get("finish_reason", ""),
                "completion_tokens": telemetry.get("completion_tokens", ""),
                "reasoning_tokens": telemetry.get("reasoning_tokens", ""),
            },
        )

    # --- medcalc_bodhi_real_two_pass ---
    if args.method in REAL_BODHI_TWO_PASS_METHODS:
        pass1_prompt = build_bodhi_pass1_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            relevant_entities=relevant_entities,
            max_case_words=args.max_case_words,
            calculator_name=str(row.get("calculator_name", "")),
        )
        pass1_raw = call_model(
            client=client,
            model=model,
            prompt=pass1_prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=args.max_tokens,
        )
        pass1_json = parse_bodhi_pass1_json(pass1_raw)
        pass1_prompt_tokens = estimate_text_tokens(pass1_prompt)
        pass1_completion_tokens = estimate_text_tokens(pass1_raw)

        pass2_prompt = build_bodhi_pass2_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            output_type=str(row["output_type"]),
            relevant_entities=relevant_entities,
            max_case_words=args.max_case_words,
            pass1_analysis=pass1_raw,
        )
        pass2_raw = call_model(
            client=client,
            model=model,
            prompt=pass2_prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=args.max_tokens,
        )
        parsed = parse_candidate_prediction(pass2_raw, str(row["output_type"]))
        pass2_prompt_tokens = estimate_text_tokens(pass2_prompt)
        pass2_completion_tokens = estimate_text_tokens(pass2_raw)
        total_prompt_tokens = pass1_prompt_tokens + pass2_prompt_tokens
        total_completion_tokens = pass1_completion_tokens + pass2_completion_tokens

        variables = pass1_json.get("variables", [])
        missing_count = sum(1 for v in variables if v.get("missing"))
        ambiguous_count = sum(1 for v in variables if v.get("ambiguous"))
        confidence = pass1_json.get("confidence", "")
        has_low_confidence = confidence == "LOW"

        return MethodExecutionResult(
            raw_prediction=pass2_raw,
            parsed_prediction=parsed.parsed_prediction,
            normalized_prediction=parsed.normalized_prediction,
            metadata={
                "icl_example_id": "",
                "gate_triggered": False,
                "adjudication_invoked": False,
                "retry_invoked": False,
                "selection_source": "bodhi_two_pass",
                "candidate_predictions": "[]",
                "candidate_raw_predictions": "[]",
                "agreement_signal_triggered": False,
                "uncertainty_signal_triggered": has_low_confidence,
                "verifier_signal_triggered": False,
                "verifier_label": "",
                "verifier_rationale": "",
                "verifier_risk_score": "",
                "signal_count": int(has_low_confidence),
                "escalation_tier": "stable",
                "llm_call_count": 2,
                "prompt_token_proxy": total_prompt_tokens,
                "completion_token_proxy": total_completion_tokens,
                "primary_prompt_token_proxy": pass2_prompt_tokens,
                "primary_completion_token_proxy": pass2_completion_tokens,
                "primary_prompt_hash": stable_text_hash(pass2_prompt),
                "candidate_parse_count": 1 if parsed.normalized_prediction else 0,
                "candidate_unique_count": 1 if parsed.normalized_prediction else 0,
                "candidate_consensus_margin": 1 if parsed.normalized_prediction else 0,
                "candidate_numeric_spread": "",
                "candidate_prompt_token_proxy": 0,
                "candidate_completion_token_proxy": 0,
                "candidate_prompt_hashes": "[]",
                "adjudication_prompt_token_proxy": 0,
                "adjudication_completion_token_proxy": 0,
                "adjudication_prompt_hash": "",
                "bodhi_real_two_pass": True,
                "bodhi_pass1_raw": pass1_raw,
                "bodhi_pass1_confidence": confidence,
                "bodhi_pass1_variable_count": len(variables),
                "bodhi_pass1_missing_count": missing_count,
                "bodhi_pass1_ambiguous_count": ambiguous_count,
                "bodhi_pass1_prompt_token_proxy": pass1_prompt_tokens,
                "bodhi_pass1_completion_token_proxy": pass1_completion_tokens,
                "bodhi_pass1_prompt_hash": stable_text_hash(pass1_prompt),
            },
        )

    # --- medcalc_open_book_bodhi ---
    # Formula is shown in Pass 1 so extraction uses the actual formula text, not recalled knowledge.
    # Pass 2 receives both the formula (via Pass 1 analysis) and the structured variable JSON.
    # Ablation ladder: closed-book OS CoT -> OB-F -> OB-BODHI -> OB-FV (oracle variables).
    if args.method in OPEN_BOOK_BODHI_METHODS:
        pass1_prompt = build_open_book_bodhi_pass1_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            relevant_entities=relevant_entities,
            max_case_words=args.max_case_words,
            calculator_name=str(row.get("calculator_name", "")),
            suppress_formula=suppress_formula,
        )
        pass1_raw = call_model(
            client=client,
            model=model,
            prompt=pass1_prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=args.max_tokens,
        )
        pass1_json = parse_bodhi_pass1_json(pass1_raw)
        pass1_prompt_tokens = estimate_text_tokens(pass1_prompt)
        pass1_completion_tokens = estimate_text_tokens(pass1_raw)

        pass2_prompt = build_bodhi_pass2_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            output_type=str(row["output_type"]),
            relevant_entities=relevant_entities,
            max_case_words=args.max_case_words,
            pass1_analysis=pass1_raw,
        )
        pass2_raw = call_model(
            client=client,
            model=model,
            prompt=pass2_prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=args.max_tokens,
        )
        parsed = parse_candidate_prediction(pass2_raw, str(row["output_type"]))
        pass2_prompt_tokens = estimate_text_tokens(pass2_prompt)
        pass2_completion_tokens = estimate_text_tokens(pass2_raw)
        total_prompt_tokens = pass1_prompt_tokens + pass2_prompt_tokens
        total_completion_tokens = pass1_completion_tokens + pass2_completion_tokens

        variables = pass1_json.get("variables", [])
        missing_count = sum(1 for v in variables if v.get("missing"))
        ambiguous_count = sum(1 for v in variables if v.get("ambiguous"))
        confidence = pass1_json.get("confidence", "")
        has_low_confidence = confidence == "LOW"

        return MethodExecutionResult(
            raw_prediction=pass2_raw,
            parsed_prediction=parsed.parsed_prediction,
            normalized_prediction=parsed.normalized_prediction,
            metadata={
                "icl_example_id": "",
                "gate_triggered": False,
                "adjudication_invoked": False,
                "retry_invoked": False,
                "selection_source": "open_book_bodhi_two_pass",
                "candidate_predictions": "[]",
                "candidate_raw_predictions": "[]",
                "agreement_signal_triggered": False,
                "uncertainty_signal_triggered": has_low_confidence,
                "verifier_signal_triggered": False,
                "verifier_label": "",
                "verifier_rationale": "",
                "verifier_risk_score": "",
                "signal_count": int(has_low_confidence),
                "escalation_tier": "stable",
                "llm_call_count": 2,
                "prompt_token_proxy": total_prompt_tokens,
                "completion_token_proxy": total_completion_tokens,
                "primary_prompt_token_proxy": pass2_prompt_tokens,
                "primary_completion_token_proxy": pass2_completion_tokens,
                "primary_prompt_hash": stable_text_hash(pass2_prompt),
                "candidate_parse_count": 1 if parsed.normalized_prediction else 0,
                "candidate_unique_count": 1 if parsed.normalized_prediction else 0,
                "candidate_consensus_margin": 1 if parsed.normalized_prediction else 0,
                "candidate_numeric_spread": "",
                "candidate_prompt_token_proxy": 0,
                "candidate_completion_token_proxy": 0,
                "candidate_prompt_hashes": "[]",
                "adjudication_prompt_token_proxy": 0,
                "adjudication_completion_token_proxy": 0,
                "adjudication_prompt_hash": "",
                "open_book": True,
                "bodhi_real_two_pass": True,
                "bodhi_pass1_raw": pass1_raw,
                "bodhi_pass1_confidence": confidence,
                "bodhi_pass1_variable_count": len(variables),
                "bodhi_pass1_missing_count": missing_count,
                "bodhi_pass1_ambiguous_count": ambiguous_count,
                "bodhi_pass1_prompt_token_proxy": pass1_prompt_tokens,
                "bodhi_pass1_completion_token_proxy": pass1_completion_tokens,
                "bodhi_pass1_prompt_hash": stable_text_hash(pass1_prompt),
            },
        )

    # --- medcalc_tool_extract_solve ---
    # One entity-free, formula-free extraction call followed by deterministic
    # computation. Tool failures abstain; this arm never calls an LLM fallback.
    # Extraction uses --tool-extraction-max-case-words (default 0 = full note),
    # not the OS/OB 250-word cap, so labs later in the note still get extracted.
    if args.method in TOOL_EXTRACT_SOLVE_METHODS:
        calculator_name = str(row.get("calculator_name", ""))
        if not has_tool_calculator(calculator_name):
            return _unsupported_tool_result(calculator_name, tool_fallback="abstain")
        solver_variable_names = required_variable_names(calculator_name)
        extraction_max_case_words = _extraction_max_case_words(args)
        extraction_prompt = build_open_book_bodhi_pass1_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            relevant_entities="",
            max_case_words=extraction_max_case_words,
            calculator_name=calculator_name,
            suppress_formula=True,
            required_variables=solver_variable_names,
        )
        extraction_raw = call_model(
            client=client,
            model=model,
            prompt=extraction_prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=getattr(args, "tool_extraction_max_tokens", 512),
        )
        extraction_json = parse_bodhi_pass1_json(extraction_raw)
        prompt_tokens = estimate_text_tokens(extraction_prompt)
        completion_tokens = estimate_text_tokens(extraction_raw)
        tool_supported = True
        tool_result = None
        tool_error = ""
        tool_status = "extraction_invalid"

        try:
            if not extraction_json.get("schema_valid"):
                raise ValueError("extraction JSON did not include a valid variable list")
            if extraction_json.get("missing_or_ambiguous_count", 0):
                raise ValueError("extraction JSON marked one or more variables missing or ambiguous")
            tool_status = "computation_error"
            tool_result = compute_tool_answer(calculator_name, extraction_json)
            tool_status = tool_result.status
        except Exception as exc:
            tool_error = str(exc)

        if tool_result is not None:
            raw_prediction = f"Final answer: {tool_result.answer}"
            parsed = parse_candidate_prediction(
                raw_prediction,
                str(row["output_type"]),
            )
            parsed_prediction = parsed.parsed_prediction
            normalized_prediction = parsed.normalized_prediction
            selection_source = "tool_computed"
        else:
            raw_prediction = ""
            parsed_prediction = ""
            normalized_prediction = ""
            selection_source = "tool_abstained"

        confidence = extraction_json.get("confidence", "")
        low_confidence = confidence == "LOW"
        tool_failed = tool_result is None
        return MethodExecutionResult(
            raw_prediction=raw_prediction,
            parsed_prediction=parsed_prediction,
            normalized_prediction=normalized_prediction,
            metadata={
                "icl_example_id": "",
                "gate_triggered": tool_failed,
                "adjudication_invoked": False,
                "retry_invoked": False,
                "selection_source": selection_source,
                "candidate_predictions": "[]",
                "candidate_raw_predictions": "[]",
                "agreement_signal_triggered": False,
                "uncertainty_signal_triggered": low_confidence,
                "verifier_signal_triggered": tool_failed,
                "verifier_label": "tool_unavailable" if tool_failed else "",
                "verifier_rationale": (
                    tool_error if tool_failed else tool_result.rationale
                ),
                "verifier_risk_score": "1.00" if tool_failed else "0.00",
                "signal_count": int(low_confidence) + int(tool_failed),
                "escalation_tier": "abstain" if tool_failed else "tool_computed",
                "llm_call_count": 1,
                "prompt_token_proxy": prompt_tokens,
                "completion_token_proxy": completion_tokens,
                "primary_prompt_token_proxy": prompt_tokens,
                "primary_completion_token_proxy": completion_tokens,
                "primary_prompt_hash": stable_text_hash(extraction_prompt),
                "candidate_parse_count": int(bool(normalized_prediction)),
                "candidate_unique_count": int(bool(normalized_prediction)),
                "candidate_consensus_margin": int(bool(normalized_prediction)),
                "candidate_numeric_spread": "",
                "candidate_prompt_token_proxy": 0,
                "candidate_completion_token_proxy": 0,
                "candidate_prompt_hashes": "[]",
                "adjudication_prompt_token_proxy": 0,
                "adjudication_completion_token_proxy": 0,
                "adjudication_prompt_hash": "",
                "entity_mode": "none",
                "suppress_formula": True,
                "tool_fallback": "abstain",
                "open_book": False,
                "bodhi_tool_verified": True,
                "tool_supported": tool_supported,
                "tool_status": tool_status,
                "tool_error": tool_error,
                "tool_answer": tool_result.answer if tool_result is not None else "",
                "tool_rationale": (
                    tool_result.rationale if tool_result is not None else ""
                ),
                "tool_variables_used": json.dumps(
                    tool_result.variables_used if tool_result is not None else {},
                    ensure_ascii=True,
                ),
                "required_variable_names": json.dumps(
                    solver_variable_names,
                    ensure_ascii=True,
                ),
                "tool_extraction_max_tokens": getattr(
                    args, "tool_extraction_max_tokens", 512
                ),
                "tool_extraction_max_case_words": extraction_max_case_words,
                "abstained": tool_failed,
                "bodhi_pass1_raw": extraction_raw,
                "bodhi_pass1_confidence": confidence,
                "bodhi_pass1_variable_count": len(
                    extraction_json.get("variables", [])
                ),
                "bodhi_pass1_missing_count": extraction_json.get(
                    "missing_or_ambiguous_count", 0
                ),
                "bodhi_pass1_ambiguous_count": extraction_json.get(
                    "missing_or_ambiguous_count", 0
                ),
                "bodhi_pass1_prompt_token_proxy": prompt_tokens,
                "bodhi_pass1_completion_token_proxy": completion_tokens,
                "bodhi_pass1_prompt_hash": stable_text_hash(extraction_prompt),
            },
        )

    # --- E1: medcalc_tool_open_book_solve ---
    # Same inputs as medcalc_open_book (formula text plus gold entities); the
    # model translates the given formula into a tree and the evaluator computes
    # it. Differencing against medcalc_open_book isolates arithmetic execution.
    if args.method in TOOL_OPEN_BOOK_SOLVE_METHODS:
        calculator_name = str(row.get("calculator_name", ""))
        output_type = str(row["output_type"])
        max_words = args.max_case_words
        if output_type == DATE_OUTPUT_TYPE:
            unsupported = _unsupported_tool_result(calculator_name, tool_fallback="abstain")
            unsupported.metadata.update({
                "tool_status": "unsupported_output_type",
                "tool_error": "expression trees have no date arithmetic",
                "entity_mode": entity_mode,
                "suppress_formula": False,
                "tool_extraction_max_case_words": max_words,
            })
            return unsupported
        prompt_text = build_open_book_solve_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            relevant_entities=relevant_entities,
            max_case_words=max_words,
            calculator_name=calculator_name,
        )
        raw = call_model(
            client=client, model=model, prompt=prompt_text,
            retry_attempts=args.retry_attempts, retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=getattr(args, "tool_formulate_max_tokens", 768),
        )
        payload = parse_formulate_solve_json(raw)
        tool_result, tool_status, tool_error = solve_formulation(payload)
        if tool_result is not None:
            raw_prediction = f"Final answer: {tool_result.answer}"
            parsed = parse_candidate_prediction(raw_prediction, output_type)
            parsed_prediction, normalized_prediction = parsed.parsed_prediction, parsed.normalized_prediction
        else:
            raw_prediction = parsed_prediction = normalized_prediction = ""
        metadata = build_formulate_metadata(
            payload=payload, tool_result=tool_result, tool_status=tool_status,
            tool_error=tool_error, raw=raw, prompt=prompt_text,
            prompt_tokens=estimate_text_tokens(prompt_text),
            completion_tokens=estimate_text_tokens(raw), llm_call_count=1,
            normalized_prediction=normalized_prediction, max_case_words=max_words,
            max_tokens=getattr(args, "tool_formulate_max_tokens", 768),
            extra={
                "entity_mode": entity_mode,
                "suppress_formula": False,
                "open_book": True,
                "formulate_calculator_name_in_prompt": True,
            },
        )
        return MethodExecutionResult(raw_prediction, parsed_prediction, normalized_prediction, metadata)

    # --- E2: medcalc_tool_formulate_solve_vote ---
    # k sampled formulations, each evaluated independently, majority vote over
    # the computed numbers. Compare against medcalc_one_shot_self_consistency
    # at the same --num-candidates so compute is matched.
    if args.method in TOOL_FORMULATE_VOTE_METHODS:
        calculator_name = str(row.get("calculator_name", ""))
        output_type = str(row["output_type"])
        max_words = _extraction_max_case_words(args)
        if output_type == DATE_OUTPUT_TYPE:
            unsupported = _unsupported_tool_result(calculator_name, tool_fallback="abstain")
            unsupported.metadata.update({
                "tool_status": "unsupported_output_type",
                "tool_error": "expression trees have no date arithmetic",
                "entity_mode": "none", "suppress_formula": True,
                "tool_extraction_max_case_words": max_words,
            })
            return unsupported
        prompt_text = build_formulate_solve_prompt(
            case_text=str(row["case_text"]), question=str(row["question"]),
            max_case_words=max_words,
        )
        n_candidates = max(getattr(args, "num_candidates", 3), 1)
        raws, candidates, answers = [], [], []
        last_payload, last_status, last_error = {}, "formulation_invalid", ""
        prompt_tokens = completion_tokens = 0
        for _ in range(n_candidates):
            raw = call_model(
                client=client, model=model, prompt=prompt_text,
                retry_attempts=args.retry_attempts, retry_delay=args.retry_delay,
                temperature=args.candidate_temperature,
                max_tokens=getattr(args, "tool_formulate_max_tokens", 768),
            )
            raws.append(raw)
            prompt_tokens += estimate_text_tokens(prompt_text)
            completion_tokens += estimate_text_tokens(raw)
            payload = parse_formulate_solve_json(raw)
            result, status, error = solve_formulation(payload)
            last_payload, last_status, last_error = payload, status, error
            if result is not None:
                answers.append(result.answer)
                candidates.append(
                    parse_candidate_prediction(f"Final answer: {result.answer}", output_type)
                )
        if candidates:
            consensus = choose_consensus_candidate(candidates)
            selected = consensus if consensus is not None else candidates[0]
            summary = summarize_candidate_consensus(candidates)
            raw_prediction = selected.raw_prediction
            parsed_prediction = selected.parsed_prediction
            normalized_prediction = selected.normalized_prediction
            tool_status = TOOL_STATUS_COMPUTED
            tool_error = ""
            selection_source = (
                "candidate_consensus" if consensus is not None else "candidate_no_majority"
            )
        else:
            raw_prediction = parsed_prediction = normalized_prediction = ""
            summary = None
            tool_status, tool_error = last_status, last_error
            selection_source = "tool_abstained"
        metadata = build_formulate_metadata(
            payload=last_payload,
            tool_result=None if not candidates else _VoteResult(normalized_prediction),
            tool_status=tool_status, tool_error=tool_error,
            raw=raws[-1] if raws else "", prompt=prompt_text,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            llm_call_count=n_candidates, normalized_prediction=normalized_prediction,
            max_case_words=max_words,
            max_tokens=getattr(args, "tool_formulate_max_tokens", 768),
            extra={
                "entity_mode": "none",
                "selection_source": selection_source,
                "candidate_predictions": json.dumps(
                    [c.normalized_prediction for c in candidates], ensure_ascii=True
                ),
                "candidate_raw_predictions": json.dumps(raws, ensure_ascii=True),
                "candidate_parse_count": len(candidates),
                "candidate_unique_count": (
                    summary.get("candidate_unique_count", 0) if summary else 0
                ),
                "candidate_consensus_margin": (
                    summary.get("candidate_consensus_margin", 0) if summary else 0
                ),
                "formulate_candidate_answers": json.dumps(answers, ensure_ascii=True),
            },
        )
        return MethodExecutionResult(raw_prediction, parsed_prediction, normalized_prediction, metadata)

    # --- E3: medcalc_tool_formulate_solve_repair ---
    # One formulation call, then up to --formulate-repair-attempts corrective
    # turns that hand the evaluator's error back to the model.
    if args.method in TOOL_FORMULATE_REPAIR_METHODS:
        calculator_name = str(row.get("calculator_name", ""))
        output_type = str(row["output_type"])
        max_words = _extraction_max_case_words(args)
        if output_type == DATE_OUTPUT_TYPE:
            unsupported = _unsupported_tool_result(calculator_name, tool_fallback="abstain")
            unsupported.metadata.update({
                "tool_status": "unsupported_output_type",
                "tool_error": "expression trees have no date arithmetic",
                "entity_mode": "none", "suppress_formula": True,
                "tool_extraction_max_case_words": max_words,
            })
            return unsupported
        prompt_text = build_formulate_solve_prompt(
            case_text=str(row["case_text"]), question=str(row["question"]),
            max_case_words=max_words,
        )
        max_tokens = getattr(args, "tool_formulate_max_tokens", 768)
        attempts = max(int(getattr(args, "formulate_repair_attempts", 1)), 0)
        current_prompt = prompt_text
        prompt_tokens = completion_tokens = 0
        calls = 0
        repairs_used = 0
        for attempt in range(attempts + 1):
            raw = call_model(
                client=client, model=model, prompt=current_prompt,
                retry_attempts=args.retry_attempts, retry_delay=args.retry_delay,
                temperature=0.0, max_tokens=max_tokens,
            )
            calls += 1
            prompt_tokens += estimate_text_tokens(current_prompt)
            completion_tokens += estimate_text_tokens(raw)
            payload = parse_formulate_solve_json(raw)
            tool_result, tool_status, tool_error = solve_formulation(payload)
            if tool_result is not None or attempt == attempts:
                break
            repairs_used += 1
            current_prompt = build_formulate_repair_prompt(
                previous_prompt=prompt_text, previous_raw=raw, error=tool_error
            )
        if tool_result is not None:
            raw_prediction = f"Final answer: {tool_result.answer}"
            parsed = parse_candidate_prediction(raw_prediction, output_type)
            parsed_prediction, normalized_prediction = parsed.parsed_prediction, parsed.normalized_prediction
        else:
            raw_prediction = parsed_prediction = normalized_prediction = ""
        metadata = build_formulate_metadata(
            payload=payload, tool_result=tool_result, tool_status=tool_status,
            tool_error=tool_error, raw=raw, prompt=prompt_text,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            llm_call_count=calls, normalized_prediction=normalized_prediction,
            max_case_words=max_words, max_tokens=max_tokens,
            extra={
                "entity_mode": "none",
                "retry_invoked": repairs_used > 0,
                "formulate_repair_attempts_used": repairs_used,
            },
        )
        return MethodExecutionResult(raw_prediction, parsed_prediction, normalized_prediction, metadata)

    # --- medcalc_tool_program_solve ---
    # One call, same blindness as Formulate-Solve, but the answer is a Python
    # function run by program_sandbox. Dates and score rules are in scope, so
    # no output type abstains up front. Sandbox failures abstain; no LLM
    # fallback.
    if args.method in TOOL_PROGRAM_SOLVE_METHODS:
        output_type = str(row["output_type"])
        program_max_case_words = _extraction_max_case_words(args)
        unit_aware = bool(getattr(args, "unit_aware_extraction", False))
        program_open_book = bool(getattr(args, "program_open_book", False))
        program_formula_given = program_open_book or bool(
            getattr(args, "program_formula_given", False)
        )
        program_entities_given = program_open_book or bool(
            getattr(args, "program_entities_given", False)
        )
        program_calculator = str(row.get("calculator_name", "")) if program_formula_given else ""
        program_prompt = build_program_solve_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            max_case_words=program_max_case_words,
            unit_aware=unit_aware,
            open_book_formula=get_formula(program_calculator) if program_formula_given else "",
            open_book_calculator=program_calculator,
            relevant_entities=relevant_entities if program_entities_given else "",
            python_hint=bool(getattr(args, "program_python_hint", False)),
        )
        program_max_tokens = getattr(args, "tool_program_max_tokens", 1024)
        program_repair_attempts = max(int(getattr(args, "program_repair_attempts", 0)), 0)
        program_votes = max(int(getattr(args, "program_votes", 1)), 1)
        program_tokens = {"prompt": 0, "completion": 0, "calls": 0, "repairs": 0}

        def _generate_program(temperature: float, telemetry: Optional[Dict[str, Any]] = None):
            # One program, then up to --program-repair-attempts corrective
            # turns that hand the sandbox's own error back. The error text is
            # the interpreter's (NameError, SyntaxError, a rejected import),
            # never anything about the calculation, so the arm stays blind.
            # `telemetry`, when passed, is overwritten every attempt, so after
            # the loop it describes the *last* completion made -- the one
            # whose `raw` this function returns (a corrective retry if any,
            # or the single call when program_repair_attempts is 0).
            current_prompt = program_prompt
            raw = source = ""
            result = None
            for attempt in range(program_repair_attempts + 1):
                raw = call_model(
                    client=client,
                    model=model,
                    prompt=current_prompt,
                    retry_attempts=args.retry_attempts,
                    retry_delay=args.retry_delay,
                    temperature=temperature,
                    max_tokens=program_max_tokens,
                    telemetry=telemetry,
                )
                program_tokens["calls"] += 1
                program_tokens["prompt"] += estimate_text_tokens(current_prompt)
                program_tokens["completion"] += estimate_text_tokens(raw)
                source = extract_program_source(raw)
                result = run_program(source)
                if result.status == PROGRAM_STATUS_COMPUTED or attempt == program_repair_attempts:
                    break
                program_tokens["repairs"] += 1
                current_prompt = build_program_repair_prompt(
                    previous_prompt=program_prompt, previous_raw=raw, error=result.error
                )
            return raw, source, result

        program_telemetry: Dict[str, Any] = {}
        if program_votes == 1:
            program_raw, program_source, program_result = _generate_program(
                0.0, telemetry=program_telemetry
            )
            vote_candidates: List[Any] = []
            vote_raws: List[str] = []
            selection_source = ""
        else:
            # Self-consistency over programs: k sampled programs, each run
            # independently, majority vote over the computed answers.
            vote_raws, vote_candidates, vote_programs = [], [], []
            program_raw = program_source = ""
            program_result = None
            for _ in range(program_votes):
                vote_telemetry: Dict[str, Any] = {}
                raw_k, source_k, result_k = _generate_program(
                    args.candidate_temperature, telemetry=vote_telemetry
                )
                vote_raws.append(raw_k)
                if result_k.status == PROGRAM_STATUS_COMPUTED:
                    vote_programs.append((raw_k, source_k, result_k, vote_telemetry))
                    vote_candidates.append(
                        parse_candidate_prediction(f"Final answer: {result_k.answer}", output_type)
                    )
                elif program_result is None:
                    program_raw, program_source, program_result = raw_k, source_k, result_k
                    program_telemetry = vote_telemetry
            if vote_candidates:
                consensus = choose_consensus_candidate(vote_candidates)
                selected = consensus if consensus is not None else vote_candidates[0]
                selection_source = (
                    "candidate_consensus" if consensus is not None else "candidate_no_majority"
                )
                # The stored program is the one that produced the winning
                # answer, so its source, missing list and answer kind describe
                # the number the row reports.
                winner = next(i for i, c in enumerate(vote_candidates) if c is selected)
                program_raw, program_source, program_result, program_telemetry = vote_programs[winner]
            else:
                selection_source = "tool_abstained"
        computed = program_result.status == PROGRAM_STATUS_COMPUTED
        if computed:
            raw_prediction = f"Final answer: {program_result.answer}"
            parsed = parse_candidate_prediction(raw_prediction, output_type)
            parsed_prediction = parsed.parsed_prediction
            normalized_prediction = parsed.normalized_prediction
        else:
            raw_prediction = ""
            parsed_prediction = ""
            normalized_prediction = ""
        # Reuse the formulate metadata block so every formulate-family report
        # reads this arm unchanged. The program stands in for the tree.
        header_lines = [
            line[1:].strip()
            for line in program_source.splitlines()[:6]
            if line.startswith("#")
        ]
        calculation = next(
            (line.split(":", 1)[1].strip() for line in header_lines if line.lower().startswith("calculation")),
            "",
        )
        formula_text = next(
            (line.split(":", 1)[1].strip() for line in header_lines if line.lower().startswith("formula")),
            "",
        )
        payload = {
            "calculation": calculation,
            "formula_text": formula_text,
            "variables": {},
            "expression": program_source,
            "missing": list(program_result.missing),
            "confidence": "LOW" if program_result.missing else "MEDIUM",
            "schema_valid": bool(program_source),
        }

        class _ProgramAsTool:
            answer = program_result.answer
            expression = program_source
            variables_used: Dict[str, float] = {}

        metadata = build_formulate_metadata(
            payload=payload,
            tool_result=_ProgramAsTool() if computed else None,
            tool_status=program_result.status,
            tool_error=program_result.error,
            raw=program_raw,
            prompt=program_prompt,
            prompt_tokens=program_tokens["prompt"],
            completion_tokens=program_tokens["completion"],
            llm_call_count=program_tokens["calls"],
            normalized_prediction=normalized_prediction,
            max_case_words=program_max_case_words,
            max_tokens=program_max_tokens,
            extra={
                "retry_invoked": program_tokens["repairs"] > 0,
                "formulate_repair_attempts_used": program_tokens["repairs"],
                "program_repair_attempts": program_repair_attempts,
                "program_votes": program_votes,
                **({"selection_source": selection_source} if program_votes > 1 else {}),
                "candidate_predictions": json.dumps(
                    [c.normalized_prediction for c in vote_candidates], ensure_ascii=True
                ),
                "candidate_raw_predictions": json.dumps(vote_raws, ensure_ascii=True),
                "candidate_parse_count": len(vote_candidates),
                "entity_mode": "gold" if program_entities_given else "none",
                "suppress_formula": not program_formula_given,
                "formula_present": program_formula_given and bool(get_formula(program_calculator)),
                "program_answer_kind": program_result.answer_kind,
                "program_normalized": program_result.normalized,
                "unit_aware_extraction": unit_aware,
                "program_open_book": program_open_book,
                "program_formula_given": program_formula_given,
                "program_entities_given": program_entities_given,
                "program_python_hint": bool(getattr(args, "program_python_hint", False)),
                "finish_reason": program_telemetry.get("finish_reason", ""),
                "completion_tokens": program_telemetry.get("completion_tokens", ""),
                "reasoning_tokens": program_telemetry.get("reasoning_tokens", ""),
            },
        )
        return MethodExecutionResult(
            raw_prediction=raw_prediction,
            parsed_prediction=parsed_prediction,
            normalized_prediction=normalized_prediction,
            metadata=metadata,
        )

    # --- medcalc_tool_formulate_solve ---
    # One call with no calculator name, no formula and no variable list: the
    # model names the calculation, writes the formula, reads the inputs and
    # emits an expression tree; general_math_tool evaluates it exactly. Tool
    # failures abstain; this arm never calls an LLM fallback. Date outputs
    # abstain before any call since the tree has no date arithmetic.
    if args.method in TOOL_FORMULATE_SOLVE_METHODS:
        calculator_name = str(row.get("calculator_name", ""))
        output_type = str(row["output_type"])
        formulate_max_case_words = _extraction_max_case_words(args)
        if output_type == DATE_OUTPUT_TYPE:
            unsupported = _unsupported_tool_result(calculator_name, tool_fallback="abstain")
            unsupported.metadata.update(
                {
                    "tool_status": "unsupported_output_type",
                    "tool_error": "formulate_solve has no date arithmetic",
                    "entity_mode": "none",
                    "suppress_formula": True,
                    "tool_extraction_max_case_words": formulate_max_case_words,
                }
            )
            return unsupported
        formulate_prompt = build_formulate_solve_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            max_case_words=formulate_max_case_words,
            unit_aware=bool(getattr(args, "unit_aware_extraction", False)),
        )
        formulate_raw = call_model(
            client=client,
            model=model,
            prompt=formulate_prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=getattr(args, "tool_formulate_max_tokens", 768),
        )
        formulate_json = parse_formulate_solve_json(formulate_raw)
        prompt_tokens = estimate_text_tokens(formulate_prompt)
        completion_tokens = estimate_text_tokens(formulate_raw)
        tool_result = None
        tool_error = ""
        tool_status = "formulation_invalid"
        try:
            if not formulate_json.get("schema_valid"):
                raise ValueError("formulation JSON lacked an expression tree or numeric variables")
            # Only abstain on "missing" entries the tree actually references --
            # the model sometimes flags an irrelevant field (e.g. the patient's
            # name) as missing even when the computation never needed it, and
            # that shouldn't discard an otherwise-correct answer (issue #87
            # smoke test finding).
            referenced = _expression_variable_names(formulate_json["expression"])
            relevant_missing = [
                name for name in formulate_json.get("missing", []) if name in referenced
            ]
            if relevant_missing:
                raise ValueError(
                    "formulation marked inputs missing or ambiguous: "
                    + ", ".join(relevant_missing)
                )
            tool_status = "computation_error"
            tool_result = evaluate_math_ast(
                formulate_json["expression"], formulate_json["variables"]
            )
            tool_status = TOOL_STATUS_COMPUTED
        except (MathToolError, ValueError, TypeError) as exc:
            tool_error = str(exc)

        if tool_result is not None:
            raw_prediction = f"Final answer: {tool_result.answer}"
            parsed = parse_candidate_prediction(raw_prediction, output_type)
            parsed_prediction = parsed.parsed_prediction
            normalized_prediction = parsed.normalized_prediction
            selection_source = "tool_computed"
        else:
            raw_prediction = ""
            parsed_prediction = ""
            normalized_prediction = ""
            selection_source = "tool_abstained"

        confidence = formulate_json.get("confidence", "")
        low_confidence = confidence == "LOW"
        tool_failed = tool_result is None
        variables = formulate_json.get("variables", {}) or {}
        missing = formulate_json.get("missing", []) or []
        return MethodExecutionResult(
            raw_prediction=raw_prediction,
            parsed_prediction=parsed_prediction,
            normalized_prediction=normalized_prediction,
            metadata={
                "icl_example_id": "",
                "gate_triggered": tool_failed,
                "adjudication_invoked": False,
                "retry_invoked": False,
                "selection_source": selection_source,
                "candidate_predictions": "[]",
                "candidate_raw_predictions": "[]",
                "agreement_signal_triggered": False,
                "uncertainty_signal_triggered": low_confidence,
                "verifier_signal_triggered": tool_failed,
                "verifier_label": "tool_unavailable" if tool_failed else "",
                "verifier_rationale": tool_error if tool_failed else "formulate_solve",
                "verifier_risk_score": "1.00" if tool_failed else "0.00",
                "signal_count": int(low_confidence) + int(tool_failed),
                "escalation_tier": "abstain" if tool_failed else "tool_computed",
                "llm_call_count": 1,
                "prompt_token_proxy": prompt_tokens,
                "completion_token_proxy": completion_tokens,
                "primary_prompt_token_proxy": prompt_tokens,
                "primary_completion_token_proxy": completion_tokens,
                "primary_prompt_hash": stable_text_hash(formulate_prompt),
                "candidate_parse_count": int(bool(normalized_prediction)),
                "candidate_unique_count": int(bool(normalized_prediction)),
                "candidate_consensus_margin": int(bool(normalized_prediction)),
                "candidate_numeric_spread": "",
                "candidate_prompt_token_proxy": 0,
                "candidate_completion_token_proxy": 0,
                "candidate_prompt_hashes": "[]",
                "adjudication_prompt_token_proxy": 0,
                "adjudication_completion_token_proxy": 0,
                "adjudication_prompt_hash": "",
                "entity_mode": "none",
                "suppress_formula": True,
                "tool_fallback": "abstain",
                "open_book": False,
                "bodhi_tool_verified": False,
                "tool_supported": True,
                "tool_status": tool_status,
                "tool_error": tool_error,
                "tool_answer": tool_result.answer if tool_result is not None else "",
                "tool_rationale": (
                    tool_result.expression if tool_result is not None else ""
                ),
                "tool_variables_used": json.dumps(
                    tool_result.variables_used if tool_result is not None else variables,
                    ensure_ascii=True,
                ),
                "required_variable_names": "[]",
                "tool_extraction_max_tokens": getattr(
                    args, "tool_formulate_max_tokens", 768
                ),
                "tool_extraction_max_case_words": formulate_max_case_words,
                "abstained": tool_failed,
                "bodhi_pass1_raw": formulate_raw,
                "bodhi_pass1_confidence": confidence,
                "bodhi_pass1_variable_count": len(variables),
                "bodhi_pass1_missing_count": len(missing),
                "bodhi_pass1_ambiguous_count": len(missing),
                "bodhi_pass1_prompt_token_proxy": prompt_tokens,
                "bodhi_pass1_completion_token_proxy": completion_tokens,
                "bodhi_pass1_prompt_hash": stable_text_hash(formulate_prompt),
                "formulate_calculation": formulate_json.get("calculation", ""),
                "formulate_formula_text": formulate_json.get("formula_text", ""),
                "formulate_expression_json": json.dumps(
                    formulate_json.get("expression"), ensure_ascii=True
                ),
                "formulate_variables_json": json.dumps(variables, ensure_ascii=True),
                "formulate_missing_json": json.dumps(missing, ensure_ascii=True),
                "formulate_schema_valid": bool(formulate_json.get("schema_valid")),
                "formulate_calculator_name_in_prompt": False,
            },
        )

    # --- medcalc_bodhi_tool_verified ---
    # Formula-aware extraction + deterministic calculator execution. If the
    # calculator is unsupported or extraction is incomplete, fall back to the
    # BODHI two-pass answerer while retaining telemetry about the tool miss.
    if args.method in TOOL_VERIFIED_BODHI_METHODS:
        calculator_name = str(row.get("calculator_name", ""))
        tool_supported = has_tool_calculator(calculator_name)
        if not tool_supported and tool_fallback == "abstain":
            return _unsupported_tool_result(
                calculator_name,
                tool_fallback=tool_fallback,
            )
        solver_variable_names = (
            required_variable_names(calculator_name) if tool_supported else ()
        )
        skipped_extraction = False
        if not tool_supported:
            # Known-unsupported calculators cannot use the extractor output, so
            # skip that wasted call and go straight to the BODHI fallback.
            skipped_extraction = True
            tool_error = f"unsupported deterministic calculator: {calculator_name}"
            pass1_raw = (
                '{"calculator": "%s", "variables": [], "confidence": "LOW", '
                '"flags": ["unsupported_calculator"]}' % calculator_name
            )
            pass1_json = {
                "schema_valid": False,
                "variables": [],
                "confidence": "LOW",
                "missing_or_ambiguous_count": 0,
            }
            pass1_prompt = ""
            pass1_prompt_tokens = 0
            pass1_completion_tokens = 0
        else:
            pass1_prompt = build_open_book_bodhi_pass1_prompt(
                case_text=str(row["case_text"]),
                question=str(row["question"]),
                relevant_entities=relevant_entities,
                max_case_words=args.max_case_words,
                calculator_name=calculator_name,
                suppress_formula=suppress_formula,
                required_variables=solver_variable_names,
            )
            pass1_raw = call_model(
                client=client,
                model=model,
                prompt=pass1_prompt,
                retry_attempts=args.retry_attempts,
                retry_delay=args.retry_delay,
                temperature=0.0,
                max_tokens=args.max_tokens,
            )
            pass1_json = parse_bodhi_pass1_json(pass1_raw)
            pass1_prompt_tokens = estimate_text_tokens(pass1_prompt)
            pass1_completion_tokens = estimate_text_tokens(pass1_raw)
            tool_error = ""
            try:
                if not pass1_json.get("schema_valid"):
                    raise ValueError("pass1 JSON did not include a valid variable list")
                if pass1_json.get("missing_or_ambiguous_count", 0):
                    raise ValueError(
                        "pass1 JSON marked one or more variables missing or ambiguous"
                    )
                tool_result = compute_tool_answer(calculator_name, pass1_json)
                raw_prediction = f"Final answer: {tool_result.answer}"
                parsed = parse_candidate_prediction(
                    raw_prediction, str(row["output_type"])
                )
                return MethodExecutionResult(
                    raw_prediction=raw_prediction,
                    parsed_prediction=parsed.parsed_prediction,
                    normalized_prediction=parsed.normalized_prediction,
                    metadata={
                        "icl_example_id": "",
                        "gate_triggered": False,
                        "adjudication_invoked": False,
                        "retry_invoked": False,
                        "selection_source": "tool_computed",
                        "candidate_predictions": "[]",
                        "candidate_raw_predictions": "[]",
                        "agreement_signal_triggered": False,
                        "uncertainty_signal_triggered": pass1_json.get("confidence") == "LOW",
                        "verifier_signal_triggered": False,
                        "verifier_label": "",
                        "verifier_rationale": tool_result.rationale,
                        "verifier_risk_score": "0.00",
                        "signal_count": int(pass1_json.get("confidence") == "LOW"),
                        "escalation_tier": "tool_computed",
                        "llm_call_count": 1,
                        "prompt_token_proxy": pass1_prompt_tokens,
                        "completion_token_proxy": pass1_completion_tokens,
                        "primary_prompt_token_proxy": pass1_prompt_tokens,
                        "primary_completion_token_proxy": pass1_completion_tokens,
                        "primary_prompt_hash": stable_text_hash(pass1_prompt),
                        "candidate_parse_count": 1 if parsed.normalized_prediction else 0,
                        "candidate_unique_count": 1 if parsed.normalized_prediction else 0,
                        "candidate_consensus_margin": 1 if parsed.normalized_prediction else 0,
                        "candidate_numeric_spread": "",
                        "candidate_prompt_token_proxy": 0,
                        "candidate_completion_token_proxy": 0,
                        "candidate_prompt_hashes": "[]",
                        "adjudication_prompt_token_proxy": 0,
                        "adjudication_completion_token_proxy": 0,
                        "adjudication_prompt_hash": "",
                        "open_book": True,
                        "bodhi_tool_verified": True,
                        "abstained": False,
                        "required_variable_names": json.dumps(
                            solver_variable_names, ensure_ascii=True
                        ),
                        "tool_supported": True,
                        "tool_status": tool_result.status,
                        "tool_answer": tool_result.answer,
                        "tool_rationale": tool_result.rationale,
                        "tool_variables_used": json.dumps(
                            tool_result.variables_used, ensure_ascii=True
                        ),
                        "bodhi_pass1_raw": pass1_raw,
                        "bodhi_pass1_confidence": pass1_json.get("confidence", ""),
                        "bodhi_pass1_variable_count": len(
                            pass1_json.get("variables", [])
                        ),
                        "bodhi_pass1_missing_count": pass1_json.get(
                            "missing_or_ambiguous_count", 0
                        ),
                        "bodhi_pass1_ambiguous_count": pass1_json.get(
                            "missing_or_ambiguous_count", 0
                        ),
                        "bodhi_pass1_prompt_token_proxy": pass1_prompt_tokens,
                        "bodhi_pass1_completion_token_proxy": pass1_completion_tokens,
                        "bodhi_pass1_prompt_hash": stable_text_hash(pass1_prompt),
                    },
                )
            except Exception as exc:
                tool_error = str(exc)

        if tool_fallback == "abstain":
            return MethodExecutionResult(
                raw_prediction="",
                parsed_prediction="",
                normalized_prediction="",
                metadata={
                    "icl_example_id": "",
                    "gate_triggered": True,
                    "adjudication_invoked": False,
                    "retry_invoked": False,
                    "selection_source": "tool_fallback_abstain",
                    "candidate_predictions": "[]",
                    "candidate_raw_predictions": "[]",
                    "agreement_signal_triggered": False,
                    "uncertainty_signal_triggered": True,
                    "verifier_signal_triggered": True,
                    "verifier_label": "tool_unavailable",
                    "verifier_rationale": tool_error,
                    "verifier_risk_score": "1.00",
                    "signal_count": 1,
                    "escalation_tier": "abstain",
                    "llm_call_count": 1,
                    "prompt_token_proxy": pass1_prompt_tokens,
                    "completion_token_proxy": pass1_completion_tokens,
                    "primary_prompt_token_proxy": pass1_prompt_tokens,
                    "primary_completion_token_proxy": pass1_completion_tokens,
                    "primary_prompt_hash": stable_text_hash(pass1_prompt),
                    "candidate_parse_count": 0,
                    "candidate_unique_count": 0,
                    "candidate_consensus_margin": 0,
                    "candidate_numeric_spread": "",
                    "candidate_prompt_token_proxy": 0,
                    "candidate_completion_token_proxy": 0,
                    "candidate_prompt_hashes": "[]",
                    "adjudication_prompt_token_proxy": 0,
                    "adjudication_completion_token_proxy": 0,
                    "adjudication_prompt_hash": "",
                    "open_book": True,
                    "bodhi_tool_verified": True,
                    "tool_supported": tool_supported,
                    "tool_status": "abstained",
                    "tool_error": tool_error,
                    "tool_answer": "",
                    "tool_rationale": "",
                    "tool_variables_used": "{}",
                    "abstained": True,
                    "bodhi_pass1_raw": pass1_raw,
                    "bodhi_pass1_confidence": pass1_json.get("confidence", ""),
                    "bodhi_pass1_variable_count": len(pass1_json.get("variables", [])),
                    "bodhi_pass1_missing_count": pass1_json.get(
                        "missing_or_ambiguous_count", 0
                    ),
                    "bodhi_pass1_ambiguous_count": pass1_json.get(
                        "missing_or_ambiguous_count", 0
                    ),
                    "bodhi_pass1_prompt_token_proxy": pass1_prompt_tokens,
                    "bodhi_pass1_completion_token_proxy": pass1_completion_tokens,
                    "bodhi_pass1_prompt_hash": stable_text_hash(pass1_prompt),
                },
            )

        pass2_prompt = build_bodhi_pass2_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            output_type=str(row["output_type"]),
            relevant_entities=relevant_entities,
            max_case_words=args.max_case_words,
            pass1_analysis=pass1_raw,
        )
        pass2_raw = call_model(
            client=client,
            model=model,
            prompt=pass2_prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=args.max_tokens,
        )
        parsed = parse_candidate_prediction(pass2_raw, str(row["output_type"]))
        pass2_prompt_tokens = estimate_text_tokens(pass2_prompt)
        pass2_completion_tokens = estimate_text_tokens(pass2_raw)
        return MethodExecutionResult(
            raw_prediction=pass2_raw,
            parsed_prediction=parsed.parsed_prediction,
            normalized_prediction=parsed.normalized_prediction,
            metadata={
                "icl_example_id": "",
                "gate_triggered": True,
                "adjudication_invoked": False,
                "retry_invoked": True,
                "selection_source": "tool_fallback_bodhi_two_pass",
                "candidate_predictions": "[]",
                "candidate_raw_predictions": "[]",
                "agreement_signal_triggered": False,
                "uncertainty_signal_triggered": True,
                "verifier_signal_triggered": True,
                "verifier_label": "tool_unavailable",
                "verifier_rationale": tool_error,
                "verifier_risk_score": "1.00",
                "signal_count": 1,
                "escalation_tier": "tool_fallback",
                "llm_call_count": 1 if skipped_extraction else 2,
                "prompt_token_proxy": pass1_prompt_tokens + pass2_prompt_tokens,
                "completion_token_proxy": pass1_completion_tokens + pass2_completion_tokens,
                "primary_prompt_token_proxy": pass2_prompt_tokens,
                "primary_completion_token_proxy": pass2_completion_tokens,
                "primary_prompt_hash": stable_text_hash(pass2_prompt),
                "candidate_parse_count": 1 if parsed.normalized_prediction else 0,
                "candidate_unique_count": 1 if parsed.normalized_prediction else 0,
                "candidate_consensus_margin": 1 if parsed.normalized_prediction else 0,
                "candidate_numeric_spread": "",
                "candidate_prompt_token_proxy": 0,
                "candidate_completion_token_proxy": 0,
                "candidate_prompt_hashes": "[]",
                "adjudication_prompt_token_proxy": 0,
                "adjudication_completion_token_proxy": 0,
                "adjudication_prompt_hash": "",
                "open_book": True,
                "bodhi_tool_verified": True,
                "tool_supported": tool_supported,
                "tool_status": "fallback",
                "tool_error": tool_error,
                "tool_answer": "",
                "tool_rationale": "",
                "tool_variables_used": "{}",
                "abstained": False,
                "bodhi_pass1_raw": pass1_raw,
                "bodhi_pass1_confidence": pass1_json.get("confidence", ""),
                "bodhi_pass1_variable_count": len(pass1_json.get("variables", [])),
                "bodhi_pass1_missing_count": pass1_json.get("missing_or_ambiguous_count", 0),
                "bodhi_pass1_ambiguous_count": pass1_json.get("missing_or_ambiguous_count", 0),
                "bodhi_pass1_prompt_token_proxy": pass1_prompt_tokens,
                "bodhi_pass1_completion_token_proxy": pass1_completion_tokens,
                "bodhi_pass1_prompt_hash": stable_text_hash(pass1_prompt),
            },
        )

    if args.method == "medcalc_selective_semantic_gate":
        primary_max_tokens = getattr(args, "selective_gate_max_tokens", 96)
        primary_raw_prediction = call_model(
            client=client,
            model=model,
            prompt=prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=primary_max_tokens,
        )
        primary_parsed = parse_candidate_prediction(
            primary_raw_prediction,
            str(row["output_type"]),
        )
        risk_reason = detect_selective_gate_risk(
            raw_prediction=primary_raw_prediction,
            parsed=primary_parsed,
            output_type=str(row["output_type"]),
            risk_policy=getattr(args, "selective_gate_risk_policy", "balanced"),
        )
        prompt_token_proxy = estimate_text_tokens(prompt)
        completion_token_proxy = estimate_text_tokens(primary_raw_prediction)
        metadata = {
            "icl_example_id": "",
            "gate_triggered": bool(risk_reason),
            "adjudication_invoked": False,
            "retry_invoked": bool(risk_reason),
            "selection_source": "primary_stable",
            "candidate_predictions": "[]",
            "candidate_raw_predictions": "[]",
            "agreement_signal_triggered": False,
            "uncertainty_signal_triggered": risk_reason == "uncertain_answer",
            "verifier_signal_triggered": False,
            "verifier_label": "",
            "verifier_rationale": "",
            "verifier_risk_score": "",
            "signal_count": int(bool(risk_reason)),
            "escalation_tier": "stable" if not risk_reason else "selective_revision",
            "primary_raw_prediction": primary_raw_prediction,
            "primary_parsed_prediction": primary_parsed.parsed_prediction,
            "selective_gate_triggered": bool(risk_reason),
            "selective_gate_reason": risk_reason,
            "second_pass_invoked": bool(risk_reason),
            "llm_call_count": 1,
            "prompt_token_proxy": prompt_token_proxy,
            "completion_token_proxy": completion_token_proxy,
            "primary_prompt_token_proxy": prompt_token_proxy,
            "primary_completion_token_proxy": completion_token_proxy,
            "primary_prompt_hash": stable_text_hash(prompt),
        }
        if not risk_reason:
            return MethodExecutionResult(
                raw_prediction=primary_raw_prediction,
                parsed_prediction=primary_parsed.parsed_prediction,
                normalized_prediction=primary_parsed.normalized_prediction,
                metadata=metadata,
            )

        revision_prompt = build_selective_revision_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            output_type=str(row["output_type"]),
            relevant_entities=relevant_entities,
            max_case_words=args.max_case_words,
            primary_answer=primary_raw_prediction,
            primary_parsed_answer=primary_parsed.normalized_prediction,
            risk_reason=risk_reason,
        )
        metadata["llm_call_count"] = 2
        metadata["prompt_token_proxy"] += estimate_text_tokens(revision_prompt)
        metadata["revision_prompt_token_proxy"] = estimate_text_tokens(revision_prompt)
        metadata["revision_prompt_hash"] = stable_text_hash(revision_prompt)
        try:
            revision_raw_prediction = call_model(
                client=client,
                model=model,
                prompt=revision_prompt,
                retry_attempts=args.retry_attempts,
                retry_delay=args.retry_delay,
                temperature=0.0,
                max_tokens=primary_max_tokens,
            )
            metadata["completion_token_proxy"] += estimate_text_tokens(revision_raw_prediction)
            metadata["revision_completion_token_proxy"] = estimate_text_tokens(revision_raw_prediction)
            revision_parsed = parse_candidate_prediction(
                revision_raw_prediction,
                str(row["output_type"]),
            )
            if revision_parsed.normalized_prediction:
                metadata["selection_source"] = "selective_revision"
                return MethodExecutionResult(
                    raw_prediction=revision_raw_prediction,
                    parsed_prediction=revision_parsed.parsed_prediction,
                    normalized_prediction=revision_parsed.normalized_prediction,
                    metadata=metadata,
                )
            metadata["selection_source"] = (
                "primary_fallback_revision_unparsed"
                if primary_parsed.normalized_prediction
                else "revision_unparsed"
            )
            selected_raw = (
                primary_raw_prediction
                if primary_parsed.normalized_prediction
                else revision_raw_prediction
            )
            selected_parsed = (
                primary_parsed
                if primary_parsed.normalized_prediction
                else revision_parsed
            )
            return MethodExecutionResult(
                raw_prediction=selected_raw,
                parsed_prediction=selected_parsed.parsed_prediction,
                normalized_prediction=selected_parsed.normalized_prediction,
                metadata=metadata,
            )
        except Exception as exc:  # pragma: no cover - network/model behavior
            metadata["selective_revision_error"] = str(exc)
            metadata["selection_source"] = "primary_fallback_revision_error"
            return MethodExecutionResult(
                raw_prediction=primary_raw_prediction,
                parsed_prediction=primary_parsed.parsed_prediction,
                normalized_prediction=primary_parsed.normalized_prediction,
                metadata=metadata,
            )

    if args.method not in {
        "medcalc_semantic_gate",
        *UNCERTAINTY_WRAPPER_METHODS,
    }:
        # #25: persist finish_reason/usage so a blank prediction can be
        # attributed to an exhausted completion budget (finish_reason
        # "length") versus an answer emitted then lost downstream
        # (finish_reason "stop"), instead of the previous silence in which
        # an empty prediction scored as an ordinary wrong answer with no
        # recorded evidence either way.
        telemetry: Dict[str, Any] = {}
        raw_prediction = call_model(
            client=client,
            model=model,
            prompt=prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=args.max_tokens,
            telemetry=telemetry,
        )
        parsed = parse_candidate_prediction(raw_prediction, str(row["output_type"]))
        prompt_token_proxy = estimate_text_tokens(prompt)
        completion_token_proxy = estimate_text_tokens(raw_prediction)
        return MethodExecutionResult(
            raw_prediction=raw_prediction,
            parsed_prediction=parsed.parsed_prediction,
            normalized_prediction=parsed.normalized_prediction,
            metadata={
                "icl_example_id": icl_example["id"] if icl_example else "",
                "gate_triggered": False,
                "adjudication_invoked": False,
                "retry_invoked": False,
                "selection_source": "single_pass",
                "finish_reason": telemetry.get("finish_reason", ""),
                "completion_tokens": telemetry.get("completion_tokens", ""),
                "reasoning_tokens": telemetry.get("reasoning_tokens", ""),
                "candidate_predictions": "[]",
                "candidate_raw_predictions": "[]",
                "agreement_signal_triggered": False,
                "uncertainty_signal_triggered": False,
                "verifier_signal_triggered": False,
                "verifier_label": "",
                "verifier_rationale": "",
                "verifier_risk_score": "",
                "signal_count": 0,
                "escalation_tier": "stable",
                "llm_call_count": 1,
                "prompt_token_proxy": prompt_token_proxy,
                "completion_token_proxy": completion_token_proxy,
                "primary_prompt_token_proxy": prompt_token_proxy,
                "primary_completion_token_proxy": completion_token_proxy,
                "primary_prompt_hash": stable_text_hash(prompt),
                "candidate_parse_count": 1 if parsed.normalized_prediction else 0,
                "candidate_unique_count": 1 if parsed.normalized_prediction else 0,
                "candidate_consensus_margin": 1 if parsed.normalized_prediction else 0,
                "candidate_numeric_spread": "",
                "candidate_prompt_token_proxy": 0,
                "candidate_completion_token_proxy": 0,
                "candidate_prompt_hashes": "[]",
                "adjudication_prompt_token_proxy": 0,
                "adjudication_completion_token_proxy": 0,
                "adjudication_prompt_hash": "",
            },
        )

    candidates: List[ParsedCandidate] = []
    candidate_prompt_token_proxy = 0
    candidate_completion_token_proxy = 0
    candidate_prompt_hashes: List[str] = []
    for candidate_index in range(max(args.num_candidates, 1)):
        candidate_prompt = (
            build_semantic_gate_candidate_prompt(
                case_text=str(row["case_text"]),
                question=str(row["question"]),
                output_type=str(row["output_type"]),
                relevant_entities=relevant_entities,
                max_case_words=args.max_case_words,
                approach_index=candidate_index,
            )
            if args.method == "medcalc_semantic_gate"
            else prompt
        )
        candidate_prompt_token_proxy += estimate_text_tokens(candidate_prompt)
        candidate_prompt_hashes.append(stable_text_hash(candidate_prompt))
        raw_prediction = call_model(
            client=client,
            model=model,
            prompt=candidate_prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=args.candidate_temperature,
            max_tokens=args.max_tokens,
        )
        candidate_completion_token_proxy += estimate_text_tokens(raw_prediction)
        candidates.append(parse_candidate_prediction(raw_prediction, str(row["output_type"])))

    consensus = choose_consensus_candidate(candidates)
    candidate_summary = summarize_candidate_consensus(candidates)
    is_bodhi_method = args.method in BODHI_METHODS
    metadata = {
        "icl_example_id": icl_example["id"] if icl_example else "",
        "bodhi_wrapper": bool(is_bodhi_method),
        "bodhi_base_method": bodhi_base_method if is_bodhi_method else "",
        "candidate_predictions": json.dumps(
            [candidate.normalized_prediction for candidate in candidates],
            ensure_ascii=True,
        ),
        "candidate_raw_predictions": json.dumps(
            [candidate.raw_prediction for candidate in candidates],
            ensure_ascii=True,
        ),
        "candidate_prompt_token_proxy": candidate_prompt_token_proxy,
        "candidate_completion_token_proxy": candidate_completion_token_proxy,
        "candidate_prompt_hashes": json.dumps(candidate_prompt_hashes, ensure_ascii=True),
    }
    metadata.update(candidate_summary)
    if args.method == "medcalc_semantic_gate" and consensus is not None:
        metadata.update(
            {
                "gate_triggered": False,
                "adjudication_invoked": False,
                "retry_invoked": False,
                "selection_source": "candidate_consensus",
                "agreement_signal_triggered": False,
                "uncertainty_signal_triggered": False,
                "verifier_signal_triggered": False,
                "verifier_label": "",
                "verifier_rationale": "",
                "verifier_risk_score": "",
                "signal_count": 0,
                "escalation_tier": "stable",
                "llm_call_count": max(args.num_candidates, 1),
                "prompt_token_proxy": candidate_prompt_token_proxy,
                "completion_token_proxy": candidate_completion_token_proxy,
                "adjudication_prompt_token_proxy": 0,
                "adjudication_completion_token_proxy": 0,
                "adjudication_prompt_hash": "",
            }
        )
        return MethodExecutionResult(
            raw_prediction=consensus.raw_prediction,
            parsed_prediction=consensus.parsed_prediction,
            normalized_prediction=consensus.normalized_prediction,
            metadata=metadata,
        )

    if args.method == "medcalc_semantic_gate":
        adjudication_prompt = build_adjudication_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            output_type=str(row["output_type"]),
            relevant_entities=relevant_entities,
            max_case_words=args.max_case_words,
            candidates=candidates,
            calculator_name=str(row.get("calculator_name", "")),
            category=str(row.get("category", "")),
        )
        adjudication_prompt_token_proxy = estimate_text_tokens(adjudication_prompt)
        adjudication_prompt_hash = stable_text_hash(adjudication_prompt)
        raw_prediction = call_model(
            client=client,
            model=model,
            prompt=adjudication_prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=args.max_tokens,
        )
        adjudication_completion_token_proxy = estimate_text_tokens(raw_prediction)
        parsed = parse_candidate_prediction(raw_prediction, str(row["output_type"]))
        metadata.update(
            {
                "gate_triggered": True,
                "adjudication_invoked": True,
                "retry_invoked": False,
                "selection_source": "adjudication",
                "agreement_signal_triggered": True,
                "uncertainty_signal_triggered": False,
                "verifier_signal_triggered": False,
                "verifier_label": "",
                "verifier_rationale": "",
                "verifier_risk_score": "",
                "signal_count": 1,
                "escalation_tier": "adjudication",
                "llm_call_count": max(args.num_candidates, 1) + 1,
                "prompt_token_proxy": candidate_prompt_token_proxy + adjudication_prompt_token_proxy,
                "completion_token_proxy": (
                    candidate_completion_token_proxy + adjudication_completion_token_proxy
                ),
                "adjudication_prompt_token_proxy": adjudication_prompt_token_proxy,
                "adjudication_completion_token_proxy": adjudication_completion_token_proxy,
                "adjudication_prompt_hash": adjudication_prompt_hash,
            }
        )
        return MethodExecutionResult(
            raw_prediction=raw_prediction,
            parsed_prediction=parsed.parsed_prediction,
            normalized_prediction=parsed.normalized_prediction,
            metadata=metadata,
        )

    baseline_raw_prediction = call_model(
        client=client,
        model=model,
        prompt=prompt,
        retry_attempts=args.retry_attempts,
        retry_delay=args.retry_delay,
        temperature=0.0,
        max_tokens=args.max_tokens,
    )
    baseline_prompt_token_proxy = estimate_text_tokens(prompt)
    baseline_completion_token_proxy = estimate_text_tokens(baseline_raw_prediction)
    baseline_parsed = parse_candidate_prediction(
        baseline_raw_prediction,
        str(row["output_type"]),
    )
    agreement_triggered = candidate_agreement_signal(candidates)
    uncertainty_triggered = has_uncertainty_signal(baseline_raw_prediction)

    verifier_result: Optional[VerifierResult] = None
    verifier_error = ""
    try:
        verifier_prompt = build_verifier_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            relevant_entities=relevant_entities,
            proposed_answer=baseline_raw_prediction,
            max_case_words=args.max_case_words,
        )
        verifier_prompt_token_proxy = estimate_text_tokens(verifier_prompt)
        verifier_raw = call_model(
            client=client,
            model=model,
            prompt=verifier_prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=max(96, min(args.max_tokens, 160)),
        )
        verifier_completion_token_proxy = estimate_text_tokens(verifier_raw)
        verifier_result = parse_verifier_output(verifier_raw, args.verifier_risk_threshold)
    except Exception as exc:  # pragma: no cover - network/model behavior
        verifier_error = str(exc)
        verifier_prompt_token_proxy = (
            estimate_text_tokens(verifier_prompt) if "verifier_prompt" in locals() else 0
        )
        verifier_completion_token_proxy = 0
        verifier_result = VerifierResult(
            label="insufficient_information",
            risk_score=1.0,
            rationale=f"verifier_error: {exc}",
            signal_triggered=True,
        )

    signal_count = sum(
        int(flag)
        for flag in (
            agreement_triggered,
            uncertainty_triggered,
            verifier_result.signal_triggered if verifier_result is not None else True,
        )
    )
    metadata.update(
        {
            "agreement_signal_triggered": agreement_triggered,
            "uncertainty_signal_triggered": uncertainty_triggered,
            "verifier_signal_triggered": (
                verifier_result.signal_triggered if verifier_result is not None else True
            ),
            "verifier_label": verifier_result.label if verifier_result is not None else "",
            "verifier_rationale": verifier_result.rationale if verifier_result is not None else "",
            "verifier_risk_score": (
                f"{verifier_result.risk_score:.2f}" if verifier_result is not None else ""
            ),
            "signal_count": signal_count,
            "llm_call_count": max(args.num_candidates, 1) + 2,
            "prompt_token_proxy": (
                candidate_prompt_token_proxy
                + baseline_prompt_token_proxy
                + verifier_prompt_token_proxy
            ),
            "completion_token_proxy": (
                candidate_completion_token_proxy
                + baseline_completion_token_proxy
                + verifier_completion_token_proxy
            ),
            "primary_prompt_token_proxy": baseline_prompt_token_proxy,
            "primary_completion_token_proxy": baseline_completion_token_proxy,
            "primary_prompt_hash": stable_text_hash(prompt),
            "verifier_prompt_token_proxy": verifier_prompt_token_proxy,
            "verifier_completion_token_proxy": verifier_completion_token_proxy,
            "verifier_prompt_hash": stable_text_hash(verifier_prompt) if "verifier_prompt" in locals() else "",
            "guided_retry_prompt_token_proxy": 0,
            "guided_retry_completion_token_proxy": 0,
            "guided_retry_prompt_hash": "",
            "adjudication_prompt_token_proxy": 0,
            "adjudication_completion_token_proxy": 0,
            "adjudication_prompt_hash": "",
        }
    )
    if verifier_error:
        metadata["verifier_error"] = verifier_error

    if signal_count == 0:
        metadata.update(
            {
                "gate_triggered": False,
                "adjudication_invoked": False,
                "retry_invoked": False,
                "selection_source": "baseline_generator",
                "escalation_tier": "stable",
            }
        )
        return MethodExecutionResult(
            raw_prediction=baseline_raw_prediction,
            parsed_prediction=baseline_parsed.parsed_prediction,
            normalized_prediction=baseline_parsed.normalized_prediction,
            metadata=metadata,
        )

    high_instability = (
        signal_count >= 2
        or (
            verifier_result is not None
            and verifier_result.label in {"unsupported", "insufficient_information"}
        )
    )
    if not high_instability:
        retry_prompt = build_guided_retry_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            output_type=str(row["output_type"]),
            relevant_entities=relevant_entities,
            max_case_words=args.max_case_words,
            baseline_answer=baseline_raw_prediction,
            verifier_result=verifier_result,
            candidates=candidates,
            base_method=bodhi_base_method or "zero_shot_cot",
            icl_example=icl_example,
            one_shot_case_words=getattr(args, "one_shot_case_words", 120),
        )
        retry_prompt_token_proxy = estimate_text_tokens(retry_prompt)
        try:
            retry_raw_prediction = call_model(
                client=client,
                model=model,
                prompt=retry_prompt,
                retry_attempts=args.retry_attempts,
                retry_delay=args.retry_delay,
                temperature=0.0,
                max_tokens=args.max_tokens,
            )
            retry_completion_token_proxy = estimate_text_tokens(retry_raw_prediction)
            retry_parsed = parse_candidate_prediction(retry_raw_prediction, str(row["output_type"]))
            metadata.update(
                {
                    "gate_triggered": True,
                    "adjudication_invoked": False,
                    "retry_invoked": True,
                    "selection_source": "guided_retry",
                    "escalation_tier": "guided_retry",
                    "llm_call_count": metadata["llm_call_count"] + 1,
                    "prompt_token_proxy": metadata["prompt_token_proxy"] + retry_prompt_token_proxy,
                    "completion_token_proxy": (
                        metadata["completion_token_proxy"] + retry_completion_token_proxy
                    ),
                    "guided_retry_prompt_token_proxy": retry_prompt_token_proxy,
                    "guided_retry_completion_token_proxy": retry_completion_token_proxy,
                    "guided_retry_prompt_hash": stable_text_hash(retry_prompt),
                }
            )
            return MethodExecutionResult(
                raw_prediction=retry_raw_prediction,
                parsed_prediction=retry_parsed.parsed_prediction,
                normalized_prediction=retry_parsed.normalized_prediction,
                metadata=metadata,
            )
        except Exception as exc:  # pragma: no cover - network/model behavior
            metadata["guided_retry_error"] = str(exc)
            metadata.update(
                {
                    "gate_triggered": True,
                    "adjudication_invoked": False,
                    "retry_invoked": True,
                    "selection_source": "baseline_fallback_guided_retry_error",
                    "escalation_tier": "guided_retry",
                    "llm_call_count": metadata["llm_call_count"] + 1,
                    "prompt_token_proxy": metadata["prompt_token_proxy"] + retry_prompt_token_proxy,
                    "guided_retry_prompt_token_proxy": retry_prompt_token_proxy,
                    "guided_retry_completion_token_proxy": 0,
                    "guided_retry_prompt_hash": stable_text_hash(retry_prompt),
                }
            )
            return MethodExecutionResult(
                raw_prediction=baseline_raw_prediction,
                parsed_prediction=baseline_parsed.parsed_prediction,
                normalized_prediction=baseline_parsed.normalized_prediction,
                metadata=metadata,
            )

    adjudication_prompt = build_uncertainty_adjudication_prompt(
        case_text=str(row["case_text"]),
        question=str(row["question"]),
        output_type=str(row["output_type"]),
        relevant_entities=relevant_entities,
        max_case_words=args.max_case_words,
        baseline_answer=baseline_raw_prediction,
        candidates=candidates,
        verifier_result=verifier_result,
        uncertainty_triggered=uncertainty_triggered,
    )
    adjudication_prompt_token_proxy = estimate_text_tokens(adjudication_prompt)
    try:
        raw_prediction = call_model(
            client=client,
            model=model,
            prompt=adjudication_prompt,
            retry_attempts=args.retry_attempts,
            retry_delay=args.retry_delay,
            temperature=0.0,
            max_tokens=args.max_tokens,
        )
        adjudication_completion_token_proxy = estimate_text_tokens(raw_prediction)
        parsed = parse_candidate_prediction(raw_prediction, str(row["output_type"]))
        metadata.update(
            {
                "gate_triggered": True,
                "adjudication_invoked": True,
                "retry_invoked": False,
                "selection_source": "adjudication",
                "escalation_tier": "adjudication",
                "llm_call_count": metadata["llm_call_count"] + 1,
                "prompt_token_proxy": metadata["prompt_token_proxy"] + adjudication_prompt_token_proxy,
                "completion_token_proxy": (
                    metadata["completion_token_proxy"] + adjudication_completion_token_proxy
                ),
                "adjudication_prompt_token_proxy": adjudication_prompt_token_proxy,
                "adjudication_completion_token_proxy": adjudication_completion_token_proxy,
                "adjudication_prompt_hash": stable_text_hash(adjudication_prompt),
            }
        )
        return MethodExecutionResult(
            raw_prediction=raw_prediction,
            parsed_prediction=parsed.parsed_prediction,
            normalized_prediction=parsed.normalized_prediction,
            metadata=metadata,
        )
    except Exception as exc:  # pragma: no cover - network/model behavior
        metadata["adjudication_error"] = str(exc)
        retry_prompt = build_guided_retry_prompt(
            case_text=str(row["case_text"]),
            question=str(row["question"]),
            output_type=str(row["output_type"]),
            relevant_entities=relevant_entities,
            max_case_words=args.max_case_words,
            baseline_answer=baseline_raw_prediction,
            verifier_result=verifier_result,
            candidates=candidates,
            base_method=bodhi_base_method or "zero_shot_cot",
            icl_example=icl_example,
            one_shot_case_words=getattr(args, "one_shot_case_words", 120),
        )
        retry_prompt_token_proxy = estimate_text_tokens(retry_prompt)
        try:
            retry_raw_prediction = call_model(
                client=client,
                model=model,
                prompt=retry_prompt,
                retry_attempts=args.retry_attempts,
                retry_delay=args.retry_delay,
                temperature=0.0,
                max_tokens=args.max_tokens,
            )
            retry_completion_token_proxy = estimate_text_tokens(retry_raw_prediction)
            retry_parsed = parse_candidate_prediction(retry_raw_prediction, str(row["output_type"]))
            metadata.update(
                {
                    "gate_triggered": True,
                    "adjudication_invoked": True,
                    "retry_invoked": True,
                    "selection_source": "guided_retry_fallback_after_adjudication_error",
                    "escalation_tier": "adjudication",
                    "llm_call_count": metadata["llm_call_count"] + 2,
                    "prompt_token_proxy": (
                        metadata["prompt_token_proxy"]
                        + adjudication_prompt_token_proxy
                        + retry_prompt_token_proxy
                    ),
                    "completion_token_proxy": (
                        metadata["completion_token_proxy"] + retry_completion_token_proxy
                    ),
                    "adjudication_prompt_token_proxy": adjudication_prompt_token_proxy,
                    "adjudication_completion_token_proxy": 0,
                    "adjudication_prompt_hash": stable_text_hash(adjudication_prompt),
                    "guided_retry_prompt_token_proxy": retry_prompt_token_proxy,
                    "guided_retry_completion_token_proxy": retry_completion_token_proxy,
                    "guided_retry_prompt_hash": stable_text_hash(retry_prompt),
                }
            )
            return MethodExecutionResult(
                raw_prediction=retry_raw_prediction,
                parsed_prediction=retry_parsed.parsed_prediction,
                normalized_prediction=retry_parsed.normalized_prediction,
                metadata=metadata,
            )
        except Exception as retry_exc:  # pragma: no cover - network/model behavior
            metadata["guided_retry_error"] = str(retry_exc)
            metadata.update(
                {
                    "gate_triggered": True,
                    "adjudication_invoked": True,
                    "retry_invoked": True,
                    "selection_source": "baseline_fallback_adjudication_and_retry_error",
                    "escalation_tier": "adjudication",
                    "llm_call_count": metadata["llm_call_count"] + 2,
                    "prompt_token_proxy": (
                        metadata["prompt_token_proxy"]
                        + adjudication_prompt_token_proxy
                        + retry_prompt_token_proxy
                    ),
                    "adjudication_prompt_token_proxy": adjudication_prompt_token_proxy,
                    "adjudication_completion_token_proxy": 0,
                    "adjudication_prompt_hash": stable_text_hash(adjudication_prompt),
                    "guided_retry_prompt_token_proxy": retry_prompt_token_proxy,
                    "guided_retry_completion_token_proxy": 0,
                    "guided_retry_prompt_hash": stable_text_hash(retry_prompt),
                }
            )
            return MethodExecutionResult(
                raw_prediction=baseline_raw_prediction,
                parsed_prediction=baseline_parsed.parsed_prediction,
                normalized_prediction=baseline_parsed.normalized_prediction,
                metadata=metadata,
            )


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy/pandas scalar types to native Python types
    so the result is safe to pass to json.dumps (used for checkpoint rows).
    Non-finite floats (NaN/inf) become None: json.dumps's default
    allow_nan=True emits the bare tokens NaN/Infinity for them, which is not
    valid JSON and would make the checkpoint unreadable by a strict parser."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (ValueError, AttributeError, TypeError):
            return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _checkpoint_slot(batch_index: int, batch_row_index: int) -> str:
    return f"{batch_index}:{batch_row_index}"


COMPANION_HASH_MODULES = (
    "calculator_formulas.py",
    "tool_calculators.py",
    "program_sandbox.py",
    "general_math_tool.py",
)


def _checkpoint_config_hash(args: argparse.Namespace, *, model: str) -> str:
    here = Path(__file__).resolve().parent
    companion_hashes = {
        name: hashlib.sha256((here / name).read_bytes()).hexdigest()
        for name in COMPANION_HASH_MODULES
        if (here / name).is_file()
    }
    extra_formulas_path = os.environ.get("EXTRA_CALCULATOR_FORMULAS_PATH", "").strip()
    extra_formulas_sha256: Optional[str] = None
    if extra_formulas_path:
        extra_path = Path(extra_formulas_path)
        extra_formulas_sha256 = (
            hashlib.sha256(extra_path.read_bytes()).hexdigest()
            if extra_path.is_file()
            else f"missing:{extra_formulas_path}"
        )
    config = {
        key: value
        for key, value in vars(args).items()
        if key not in CHECKPOINT_OPERATIONAL_ARGS
    }
    config.update(
        {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "resolved_model": model,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "companion_sha256": companion_hashes,
            "extra_calculator_formulas_sha256": extra_formulas_sha256,
        }
    )
    encoded = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def _checkpoint_paths(
    output_dir: Path,
    *,
    seed: int,
    config_hash: str,
) -> tuple[Path, Path]:
    stem = f"checkpoint_s{seed}_{config_hash}"
    return output_dir / f"{stem}.jsonl", output_dir / f"{stem}.lock"


def _acquire_checkpoint_lock(lock_path: Path, *, run_id: str) -> Any:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock_handle.close()
        raise RuntimeError(
            f"another run already owns checkpoint lock {lock_path}"
        ) from exc
    lock_handle.seek(0)
    lock_handle.truncate()
    lock_handle.write(
        json.dumps(
            {
                "run_id": run_id,
                "acquired_at": datetime.now().isoformat(),
            }
        )
    )
    lock_handle.flush()
    return lock_handle


def _load_checkpoint_rows(checkpoint_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load completed evaluation slots, tolerating a truncated final write."""

    results_by_slot: Dict[str, Dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return results_by_slot
    valid_bytes = 0
    truncated = False
    with open(checkpoint_path, "rb") as f:
        for line_number, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                valid_bytes = f.tell()
                continue
            try:
                record = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                logger.warning(
                    "Ignoring truncated checkpoint tail at %s:%d",
                    checkpoint_path,
                    line_number,
                )
                truncated = True
                break
            record.pop("_logged_at", None)
            record.pop("_index", None)
            slot = str(record.pop(CHECKPOINT_SLOT_FIELD))
            results_by_slot[slot] = record
            valid_bytes = f.tell()
    if truncated:
        with open(checkpoint_path, "r+b") as f:
            f.truncate(valid_bytes)
    return results_by_slot


def validate_formula_mode(args: argparse.Namespace) -> None:
    """A placebo formula only means something for the single-call open-book arm; every other method either does
    not inject a formula or has its own formula-given contract, so refuse rather than silently ignore the flag."""
    if getattr(args, "formula_mode", "correct") == "correct":
        return
    if args.method not in OPEN_BOOK_METHODS:
        raise SystemExit(f"--formula-mode {args.formula_mode} is only valid with --method medcalc_open_book")
    if getattr(args, "suppress_formula", False):
        raise SystemExit("--formula-mode other than correct cannot be combined with --suppress-formula")


def main() -> int:
    args = parse_args()
    args.entity_mode = getattr(args, "entity_mode", "gold")
    # The tool arms force entity_mode to none per row, but that was a local
    # variable, so args.entity_mode kept the CLI default and the run manifest
    # recorded "gold" for a run that was given no gold entities. A5 only looked
    # right because it happened to be launched with the flag set explicitly.
    # entity_mode is the field every cross-arm comparison on this project is
    # judged against, so a manifest that misreports it is how a confounded
    # comparison gets published. Resolve it once, here, so the manifest states
    # what the run actually did.
    if args.method in ENTITY_MODE_NONE_METHODS:
        args.entity_mode = "none"
    args.suppress_formula = bool(getattr(args, "suppress_formula", False))
    validate_formula_mode(args)
    if args.method in TOOL_PROGRAM_SOLVE_METHODS:
        # Program-Solve's own open-book/formula-given/entities-given flags
        # override the blanket ENTITY_MODE_NONE_METHODS default above, same
        # as the per-row resolution in the dispatch function -- otherwise
        # E4/E5/E1F/E1E's manifests would misreport entity_mode as "none"
        # and suppress_formula as True even though those arms are given
        # gold entities and/or the formula text.
        program_open_book = bool(getattr(args, "program_open_book", False))
        formula_given = program_open_book or bool(
            getattr(args, "program_formula_given", False)
        )
        entities_given = program_open_book or bool(
            getattr(args, "program_entities_given", False)
        )
        if entities_given:
            args.entity_mode = "gold"
        args.suppress_formula = not formula_given
        # Record the resolved program-solve provenance on args so the run manifest
        # carries program_open_book and the formula/entities-given flags, not just
        # entity_mode. The manifest omitting program_open_book is what let E4's
        # directory be mistaken for a variable-blind run on issue #163.
        args.program_open_book = program_open_book
        args.program_formula_given = formula_given
        args.program_entities_given = entities_given
    args.tool_fallback = getattr(args, "tool_fallback", "llm")
    args.tool_extraction_max_tokens = getattr(
        args, "tool_extraction_max_tokens", 512
    )
    args.tool_extraction_max_case_words = getattr(
        args, "tool_extraction_max_case_words", 0
    )
    args.one_shot_case_words = int(getattr(args, "one_shot_case_words", 120))
    if args.method in TOOL_EXTRACT_SOLVE_METHODS | TOOL_ROUTER_METHODS:
        # A5/AR are definitionally entity-free, formula-free, and abstaining
        # when deterministic delegation fails.
        args.entity_mode = "none"
        args.suppress_formula = True
        args.tool_fallback = "abstain"
    load_dotenv_files()
    provider = JudgeProvider(args.provider)
    model = args.model or provider.default_model
    # MIMIC-derived data (PhysioNet DUA) may only go to a locally served model; refuse before anything is loaded,
    # written or sent (task/MIMIC_DATA_POLICY.md).
    restricted_data = is_restricted_dataset_path(args.dataset) or restricted_flag_enabled(os.environ.get(RESTRICTED_DATA_ENV))
    ensure_endpoint_allowed(provider, restricted_data)

    rows = load_hf_rows(args.dataset, args.split, revision=args.dataset_revision)
    converted = convert_rows(rows)
    calculator_subset = getattr(args, "calculator_subset", "all")
    if calculator_subset == "covered":
        converted = [
            row for row in converted if has_tool_calculator(str(row.get("calculator_name", "")))
        ]
    case_ids_file = str(getattr(args, "case_ids_file", "") or "")
    if case_ids_file:
        converted = filter_case_ids(converted, case_ids_file)
    converted = maybe_sample(converted, args.sample_size, args.seed)
    if not converted:
        raise ValueError("No rows available to evaluate")

    generated_csv_path = build_default_output_path(
        split=args.split,
        sample_size=args.sample_size,
        seed=args.seed,
        dataset_id=args.dataset,
        calculator_subset=calculator_subset,
        case_ids_file=case_ids_file,
    )
    save_csv(converted, generated_csv_path)

    args.output_root = resolve_local_output_root(args.dataset, args.output_root)
    resolved_revision = resolve_dataset_revision(args.dataset, args.dataset_revision)

    output_dir = build_results_dir(
        output_root=args.output_root,
        split=args.split,
        provider=args.provider,
        method=args.method,
        model=model,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    if calculator_subset != "all":
        # A subset run must never land in the directory the full-set report
        # globs, so it gets its own leaf next to "all".
        output_dir = output_dir.parent / f"{calculator_subset}_{output_dir.name}"
    if case_ids_file:
        output_dir = output_dir.parent / f"{Path(case_ids_file).stem}_{output_dir.name}"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_started_at = datetime.now()
    run_id = run_started_at.strftime("%Y%m%d_%H%M%S") + f"_s{args.seed}"

    client = create_client(provider=provider, restricted_data=restricted_data)
    icl_examples: Optional[List[Dict[str, Any]]] = None
    if (
        args.method == "one_shot_cot"
        or UNCERTAINTY_WRAPPER_BASE_METHODS.get(args.method) == "one_shot_cot"
        or args.method == "medcalc_one_shot_self_consistency"
        or args.method in TOOL_ROUTER_METHODS
    ):
        icl_examples = convert_rows(load_hf_rows(args.dataset, "one_shot", revision=args.dataset_revision))

    ds = pd.DataFrame(converted)
    batch_size = args.batch_size or len(ds)
    batches = build_eval_batches(
        ds=ds,
        n_batches=args.n_batches,
        batch_size=batch_size,
        random_seed=args.seed,
        sampling_mode=args.sampling_mode,
    )

    checkpoint_config_hash = _checkpoint_config_hash(args, model=model)
    checkpoint_path, checkpoint_lock_path = _checkpoint_paths(
        output_dir,
        seed=args.seed,
        config_hash=checkpoint_config_hash,
    )
    checkpoint_lock_handle = _acquire_checkpoint_lock(
        checkpoint_lock_path,
        run_id=run_id,
    )
    if args.fresh_checkpoint and checkpoint_path.exists():
        checkpoint_path.unlink()
        logger.info("Removed existing checkpoint (--fresh-checkpoint): %s", checkpoint_path)
    results_by_slot = _load_checkpoint_rows(checkpoint_path)
    n_loaded_from_checkpoint = len(results_by_slot)
    if n_loaded_from_checkpoint:
        logger.info(
            "Resuming from checkpoint: %d rows already complete (%s)",
            n_loaded_from_checkpoint,
            checkpoint_path,
        )

    start_time = time.time()

    with JSONLLogger(checkpoint_path, append=True) as checkpoint_logger:
        for batch_index, batch in enumerate(batches, start=1):
            logger.info("Processing batch %s/%s with %s rows", batch_index, len(batches), len(batch))
            for batch_row_index, (_, row) in enumerate(batch.iterrows(), start=1):
                slot = _checkpoint_slot(batch_index, batch_row_index)
                if slot in results_by_slot:
                    continue

                method_result = execute_method(
                    client=client,
                    model=model,
                    row=dict(row),
                    args=args,
                    icl_examples=icl_examples,
                )
                score = score_prediction(
                    raw_prediction=method_result.raw_prediction,
                    output_type=str(row["output_type"]),
                    ground_truth_answer=str(row["ground_truth_answer"]),
                    lower_limit=str(row["lower_limit"]),
                    upper_limit=str(row["upper_limit"]),
                )

                result_row = dict(row)
                result_row.update(
                    {
                        "run_id": run_id,
                        "dataset_id": args.dataset,
                        "revision": resolved_revision,
                        "split": args.split,
                        "provider": args.provider,
                        "model": model,
                        "sample_size": args.sample_size,
                        "seed": args.seed,
                        "batch_index": batch_index,
                        "batch_row_index": batch_row_index,
                        "method": args.method,
                        "entity_mode": args.entity_mode,
                        "suppress_formula": args.suppress_formula,
                        "formula_present": formula_present(
                            str(row.get("calculator_name", ""))
                        ),
                        "canonical_name_matched": canonical_name_matched(
                            str(row.get("calculator_name", ""))
                        ),
                        "tool_fallback": args.tool_fallback,
                        "icl_example_id": (
                            method_result.metadata.get("icl_example_id", "")
                        ),
                        "raw_prediction": method_result.raw_prediction,
                        "parsed_prediction": score.parsed_prediction,
                        "normalized_prediction": score.normalized_prediction,
                        "is_correct": score.is_correct,
                        "scoring_mode": score.scoring_mode,
                        "failure_reason": score.failure_reason,
                    }
                )
                result_row.update(method_result.metadata)
                results_by_slot[slot] = result_row
                checkpoint_logger.log_dict(
                    _json_safe(
                        {
                            **result_row,
                            CHECKPOINT_SLOT_FIELD: slot,
                        }
                    )
                )

                if args.api_delay > 0:
                    time.sleep(args.api_delay)

    runtime = time.time() - start_time
    ordered_results: List[Dict[str, Any]] = []
    missing_slots: List[str] = []
    for batch_index, batch in enumerate(batches, start=1):
        for batch_row_index, (_, row) in enumerate(batch.iterrows(), start=1):
            slot = _checkpoint_slot(batch_index, batch_row_index)
            result = results_by_slot.get(slot)
            if result is None:
                missing_slots.append(slot)
                continue
            if str(result.get("id")) != str(row["id"]):
                raise RuntimeError(
                    f"checkpoint slot {slot} expected id {row['id']!r}, "
                    f"found {result.get('id')!r}"
                )
            ordered_results.append(result)
    if missing_slots:
        raise RuntimeError(
            f"checkpoint is missing {len(missing_slots)} evaluated slots: "
            f"{', '.join(missing_slots[:5])}"
        )
    results_df = pd.DataFrame(ordered_results)

    timestamp = run_id
    timestamped_results_csv_path = output_dir / f"results_{timestamp}.csv"
    results_df.to_csv(timestamped_results_csv_path, index=False)

    summary_report = create_summary_report(
        results_df,
        split=args.split,
        provider=args.provider,
        model=model,
        method=args.method,
        runtime_seconds=runtime,
    )
    summary_path = output_dir / f"summary_report_{timestamp}.json"
    summary_path.write_text(json.dumps(summary_report, indent=2), encoding="utf-8")

    warn_if_predictions_look_truncated(
        results_df,
        model=model,
        method=args.method,
        max_tokens=args.max_tokens,
        tool_program_max_tokens=getattr(args, "tool_program_max_tokens", 1024),
    )

    manifest_path = output_dir / f"run_manifest_{timestamp}.json"
    manifest = create_run_manifest(
        script_path=__file__,
        output_paths={
            "generated_csv": generated_csv_path,
            "timestamped_results_csv": timestamped_results_csv_path,
            "summary_report": summary_path,
            "run_manifest": manifest_path,
        },
        config={
            "split": args.split,
            "sample_size": args.sample_size,
            "seed": args.seed,
            "retry_attempts": args.retry_attempts,
            "retry_delay": args.retry_delay,
            "api_delay": args.api_delay,
            "n_batches": args.n_batches,
            "batch_size": batch_size,
            "sampling_mode": args.sampling_mode,
            "max_case_words": args.max_case_words,
            "one_shot_case_words": args.one_shot_case_words,
            "method": args.method,
            "icl_example_id": args.icl_example_id,
            "icl_seed": args.icl_seed,
            "num_candidates": args.num_candidates,
            "candidate_temperature": args.candidate_temperature,
            "max_tokens": args.max_tokens,
            "tool_extraction_max_tokens": args.tool_extraction_max_tokens,
            "tool_extraction_max_case_words": args.tool_extraction_max_case_words,
            "tool_formulate_max_tokens": int(
                getattr(args, "tool_formulate_max_tokens", 768)
            ),
            "entity_mode": args.entity_mode,
            "suppress_formula": args.suppress_formula,
            "formula_mode": getattr(args, "formula_mode", "correct"),
            "formula_mapping_seed": int(getattr(args, "formula_mapping_seed", 0)),
            "program_open_book": bool(getattr(args, "program_open_book", False)),
            "program_formula_given": bool(getattr(args, "program_formula_given", False)),
            "program_entities_given": bool(getattr(args, "program_entities_given", False)),
            "program_python_hint": bool(getattr(args, "program_python_hint", False)),
            "program_repair_attempts": max(int(getattr(args, "program_repair_attempts", 0)), 0),
            "program_votes": max(int(getattr(args, "program_votes", 1)), 1),
            "formulate_repair_attempts": max(
                int(getattr(args, "formulate_repair_attempts", 1)), 0
            ),
            "tool_fallback": args.tool_fallback,
            "calculator_subset": calculator_subset,
            "case_ids_file": case_ids_file,
            "unit_aware_extraction": bool(getattr(args, "unit_aware_extraction", False)),
            "tool_program_max_tokens": getattr(args, "tool_program_max_tokens", 1024),
            "checkpoint_config_hash": checkpoint_config_hash,
            "selective_gate_risk_policy": args.selective_gate_risk_policy,
            "selective_gate_max_tokens": args.selective_gate_max_tokens,
            "run_id": run_id,
            "run_started_at": run_started_at.isoformat(),
        },
        dataset={
            "dataset_id": args.dataset,
            "revision": resolved_revision,
            "split": args.split,
            "input_path": str(generated_csv_path),
            "n_rows_loaded": len(converted),
            "n_cases_processed": len(results_df),
            **local_dataset_provenance(args.dataset),
        },
        task="free_text",
        provider=args.provider,
        model=model,
        runtime_seconds=runtime,
        extra={
            "benchmark": "medcalc_bench",
            "method": args.method,
            "run_id": run_id,
            "icl_example_id": (
                args.icl_example_id if args.icl_example_id else None
            ),
            "resumed_from_checkpoint": n_loaded_from_checkpoint > 0,
            "n_rows_loaded_from_checkpoint": n_loaded_from_checkpoint,
            # data declaration (task/MIMIC_DATA_POLICY.md): hostname only, no URL, query or credentials
            "data_policy": {
                "restricted_data": restricted_data,
                "endpoint_host": (
                    "huggingface_local" if provider == JudgeProvider.HUGGINGFACE_LOCAL
                    else (urlparse(provider.base_url or "").hostname or provider.value)
                ),
                "endpoint_allowed": True,
            },
        },
    )
    save_run_manifest(manifest, manifest_path)

    logger.info("Generated CSV: %s", generated_csv_path)
    logger.info("Timestamped results CSV: %s", timestamped_results_csv_path)
    logger.info("Summary report: %s", summary_path)
    logger.info("Run manifest: %s", manifest_path)
    checkpoint_path.unlink(missing_ok=True)
    checkpoint_lock_path.unlink(missing_ok=True)
    checkpoint_lock_handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
