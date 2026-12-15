"""Publishable copies of the MIMIC-IV result CSVs (#223).

The runner's per-case CSV carries the note (`case_text`), the gold variables, the model's free text
and the MIMIC admission id inside `id`. All of that is PhysioNet DUA data and stays on the cluster.
This script writes, for every results_*.csv under output/experiments/mimic_calc_<family>/, a copy
with the same relative path that keeps only the explicit KEEP allowlist (the columns read by
analysis/external_dataset_gaps.py plus per-file run-configuration metadata and fixed calculator
templates), drops known runner columns in DROP, fails closed on any unknown column, and replaces
`id` by an HMAC of it with a key that never leaves the cluster, so rows still pair across arms and
seeds. The read-out (analysis/external_dataset_gaps.py) runs on the cluster against the full files;
the committed `gaps.csv` and these redacted files are what the repository holds.

Every kept cell in TEMPLATE_COLUMNS (`question`) may be up to MAX_TEMPLATE_LEN characters (800; the
longest v2 question is 598) and must be identical for every row of the same calculator in the file
(checked regardless of length, even for short strings), so it cannot carry case text. Every other
kept cell must be numeric, boolean, empty, or text of at most MAX_TEXT_LEN characters (calculator
names, status labels, run-config strings). Anything else raises FreeTextError and no output file is
written.

  python analysis/redact_mimic_results.py --src output/experiments --dst /path/to/worktree/output/experiments \
      --key-file datasets/mimic_calc/.id_key
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import hmac
import os
import secrets
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)

# Explicit allowlist of columns retained in publishable CSVs:
#   1. The 12 columns read by analysis/external_dataset_gaps.py (`COLS`).
#   2. Calculator metadata & fixed template (`question`, `category`, `scoring_mode`).
#   3. Per-file run-configuration flags (provider, model, method, split, arm flags).
KEEP_ORDER = (
    # COLS read by analysis/external_dataset_gaps.py (and assert_arm_config):
    "id",
    "seed",
    "is_correct",
    "calculator_name",
    "output_type",
    "tool_status",
    "run_id",
    "entity_mode",
    "program_open_book",
    "open_book",
    "formula_present",
    "suppress_formula",
    # Fixed calculator metadata / template:
    "question",
    "category",
    "scoring_mode",
    # Per-file run-configuration columns:
    "dataset_id",
    "revision",
    "split",
    "note_type",
    "provider",
    "model",
    "method",
    "sample_size",
    "tool_fallback",
    "tool_supported",
    "tool_extraction_max_tokens",
    "tool_extraction_max_case_words",
    "unit_aware_extraction",
    "program_formula_given",
    "program_entities_given",
    "program_python_hint",
    "program_repair_attempts",
    "program_votes",
    "formulate_calculator_name_in_prompt",
)
KEEP = frozenset(KEEP_ORDER)

# Known runner columns stripped during redaction. Any column absent from KEEP | DROP
# raises FreeTextError so newly added runner columns fail closed until classified.
DROP = frozenset(
    {
        # Clinical note text, gold variables, and case-level gold/computed values:
        "case_text",
        "relevant_entities",
        "ground_truth_explanation",
        "ground_truth_answer",
        "lower_limit",
        "upper_limit",
        "tool_answer",
        "tool_variables_used",
        "required_variable_names",
        # Model free-text, candidate, verifier, and tool/program output columns:
        "raw_prediction",
        "normalized_prediction",
        "parsed_prediction",
        "candidate_raw_predictions",
        "candidate_predictions",
        "candidate_prompt_hashes",
        "verifier_rationale",
        "verifier_label",
        "verifier_risk_score",
        "verifier_signal_triggered",
        "tool_error",
        "tool_rationale",
        "bodhi_pass1_raw",
        "bodhi_pass1_ambiguous_count",
        "bodhi_pass1_completion_token_proxy",
        "bodhi_pass1_confidence",
        "bodhi_pass1_missing_count",
        "bodhi_pass1_prompt_hash",
        "bodhi_pass1_prompt_token_proxy",
        "bodhi_pass1_variable_count",
        "bodhi_tool_verified",
        "formulate_calculation",
        "formulate_candidate_answers",
        "formulate_expression_json",
        "formulate_formula_text",
        "formulate_missing_json",
        "formulate_repair_attempts_used",
        "formulate_schema_valid",
        "formulate_variables_json",
        "program_answer_kind",
        "program_normalized",
        # Unused per-case accounting, token counts, prompt hashes, and routing columns:
        "abstained",
        "adjudication_completion_token_proxy",
        "adjudication_invoked",
        "adjudication_prompt_hash",
        "adjudication_prompt_token_proxy",
        "agreement_signal_triggered",
        "batch_index",
        "batch_row_index",
        "candidate_completion_token_proxy",
        "candidate_consensus_margin",
        "candidate_numeric_spread",
        "candidate_parse_count",
        "candidate_prompt_token_proxy",
        "candidate_unique_count",
        "canonical_name_matched",
        "completion_token_proxy",
        "completion_tokens",
        "escalation_tier",
        "failure_reason",
        "finish_reason",
        "gate_triggered",
        "icl_example_id",
        "llm_call_count",
        "primary_completion_token_proxy",
        "primary_prompt_hash",
        "primary_prompt_token_proxy",
        "prompt_token_proxy",
        "reasoning_tokens",
        "retry_invoked",
        "selection_source",
        "signal_count",
        "uncertainty_signal_triggered",
    }
)
KNOWN_COLUMNS = KEEP | DROP

ID_COLUMNS = ("id",)
MAX_TEXT_LEN = 128
TEMPLATE_COLUMNS = ("question",)
MAX_TEMPLATE_LEN = 800  # v2 MedCalc-Bench questions run to 598 characters (#231)
_BOOL_OR_EMPTY = {"", "true", "false", "none", "nan", "null"}


class FreeTextError(ValueError):
    """An unknown column, varying template, or over-length text cell was encountered."""


def is_numeric_or_bool(value: str) -> bool:
    v = value.strip()
    if v.lower() in _BOOL_OR_EMPTY:
        return True
    try:
        float(v)
        return True
    except ValueError:
        return False


def check_columns(columns, where: str = "") -> None:
    """Fail closed if any column is outside KEEP | DROP."""
    unknown = [c for c in columns if c not in KNOWN_COLUMNS]
    if unknown:
        prefix = f"{where}: " if where else ""
        raise FreeTextError(
            f"{prefix}unknown column(s) {unknown!r}; classify in KEEP or DROP before redacting"
        )


def check_row(row, templates, where: str = "") -> None:
    """Raise FreeTextError when a kept cell could carry note or model free text."""
    calc = row.get("calculator_name", "")
    for col, value in row.items():
        if col not in KEEP:
            raise FreeTextError(f"{where}: column {col!r} is not in KEEP")
        value = "" if value is None else str(value)
        if col in TEMPLATE_COLUMNS:
            if len(value) > MAX_TEMPLATE_LEN:
                raise FreeTextError(
                    f"{where}: column {col!r} holds {len(value)} characters of text (limit {MAX_TEMPLATE_LEN})"
                )
            first = templates.setdefault((col, calc), value)
            if first != value:
                raise FreeTextError(
                    f"{where}: column {col!r} differs between rows of {calc!r}; not a fixed template"
                )
            continue
        if len(value) <= MAX_TEXT_LEN or is_numeric_or_bool(value):
            continue
        raise FreeTextError(
            f"{where}: column {col!r} holds {len(value)} characters of text (limit {MAX_TEXT_LEN})"
        )


def load_key(path: Path, *, create: bool = False) -> bytes:
    if not path.exists():
        if not create:
            raise FileNotFoundError(
                f"HMAC key file not found: {path} (pass --new-key or create=True to create a new key)"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(secrets.token_bytes(32))
        os.chmod(path, 0o600)
    return path.read_bytes()


def hash_id(value: str, key: bytes) -> str:
    return "mimic-" + hmac.new(key, value.encode("utf-8"), hashlib.sha256).hexdigest()[:24]


def redact_rows(rows, key: bytes, where: str = ""):
    """Yield rows keeping only KEEP columns and hashed ids; raises FreeTextError on unknown columns or free text."""
    templates = {}
    for i, row in enumerate(rows, 1):
        row_where = f"{where} row {i}".strip()
        check_columns(row.keys(), where=row_where)
        out = {k: v for k, v in row.items() if k in KEEP}
        check_row(out, templates, where=row_where)
        for c in ID_COLUMNS:
            if c in out:
                out[c] = hash_id(out[c], key)
        yield out


def redact_file(src: Path, dst: Path, key: bytes) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open(newline="", encoding="utf-8") as fh_in:
        reader = csv.DictReader(fh_in)
        if reader.fieldnames is None:
            raise FreeTextError(f"{src}: empty CSV header")
        check_columns(reader.fieldnames, where=str(src))
        fields = [c for c in reader.fieldnames if c in KEEP]
        rows = list(redact_rows(reader, key, where=str(src)))  # raises before anything is written
    tmp = dst.with_name(dst.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh_out:
        writer = csv.DictWriter(fh_out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, dst)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="output/experiments")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--key-file", default="datasets/mimic_calc/.id_key")
    ap.add_argument("--new-key", action="store_true", help="Create --key-file if it does not exist")
    ap.add_argument("--pattern", default="mimic_calc_*/**/results_*.csv")
    a = ap.parse_args(argv)
    key = load_key(Path(a.key_file), create=a.new_key)
    files = sorted(glob.glob(str(Path(a.src) / a.pattern), recursive=True))
    total = 0
    for f in files:
        rel = Path(f).relative_to(a.src)
        total += redact_file(Path(f), Path(a.dst) / rel, key)
    print(f"{len(files)} files, {total} rows -> {a.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
