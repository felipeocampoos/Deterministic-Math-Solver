"""Where a solver arm loses its cases, on one seed, before anything else is run.

The headline numbers (A6 27% on the covered 440 against A5 97%) say the
solver arm lost, not why. This script splits one seed of a solver arm into the
buckets that decide what to change next:

  * no number at all: the model never produced a runnable formulation
    (tool_status formulation_invalid / computation_error / program_*),
  * structurally out of scope: date outputs the tree cannot express,
  * computed but wrong: a formulation ran and missed the tolerance,
  * correct.

It then lists, per calculator, accuracy against the hand-written A5
calculators, and for a reference free-text arm (A3 by default) the cases that
arm gets right and the solver gets wrong, again bucketed by tool_status, with
a few formulas printed so the reader can see whether the miss is knowledge,
units, or the interface.

Usage:
  python analysis/formulate_failure_buckets.py \
      --arms-root output/experiments/medcalc_bench_decomp_ladder_qwen \
      --solver A6 --reference A3 --seed 42 [--leaf all|covered_all] [--out DIR]

Reads results CSVs only; it never re-runs anything.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

_ANALYSIS_DIR = Path(__file__).resolve().parent
_MODULE_DIR = _ANALYSIS_DIR.parent
for candidate in (_ANALYSIS_DIR, _MODULE_DIR):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from results_glob import seed_files  # noqa: E402

NO_NUMBER_STATUSES = {
    "formulation_invalid",
    "computation_error",
    "program_invalid",
    "program_rejected",
    "program_error",
    "program_timeout",
    "program_bad_return",
}
OUT_OF_SCOPE_STATUSES = {"unsupported_output_type"}
COMPUTED_STATUS = "computed"

ARM_METHODS = {
    "A1": "one_shot_cot",
    "A3": "medcalc_open_book",
    "A3b": "medcalc_open_book",
    "A5": "medcalc_tool_extract_solve",
    "A6": "medcalc_tool_formulate_solve",
    "A6U": "medcalc_tool_formulate_solve",
    "A7": "medcalc_tool_open_book_solve",
    "A8": "medcalc_tool_formulate_solve_vote",
    "A9": "medcalc_tool_formulate_solve_repair",
    "E1": "medcalc_tool_program_solve",
    "E1U": "medcalc_tool_program_solve",
    "E1H": "medcalc_tool_program_solve",
    "E4": "medcalc_tool_program_solve",
    "E5": "medcalc_tool_program_solve",
    "E1R": "medcalc_tool_program_solve",
    "E1V": "medcalc_tool_program_solve",
    "E1RV": "medcalc_tool_program_solve",
    "E5R": "medcalc_tool_program_solve",
    "E4R": "medcalc_tool_program_solve",
}

# What each arm's per-case results must say it did, so a directory-path label can
# be checked against the run's own record. These are the CSV columns, which are
# authoritative: run_manifest.json's config block has historically misreported
# entity_mode and omits program_open_book (see output/experiments/PROVENANCE.md),
# which is how a confounded comparison gets read as "Program-Solve vs Open-book".
# Only columns meaningful for an arm are listed; a column absent from an older CSV
# is skipped (it cannot be checked), so the guard only fires on a present-but-wrong
# value, never on legitimately older data. Booleans are matched case-insensitively
# against the CSV's string form ("True"/"False"); entity_mode against "gold"/"none".
ARM_EXPECTED_CONFIG = {
    # Free-text arms.
    "A1": {"entity_mode": "none"},                  # Note only
    "A2": {"entity_mode": "gold"},                  # Note only + gold variables
    "A3": {"entity_mode": "gold", "formula_present": True, "open_book": True},   # Open-book arithmetic
    "A3b": {"entity_mode": "gold", "suppress_formula": True},                    # Page without formula
    # Deterministic-delegation arms (entity-free by definition).
    "A5": {"entity_mode": "none"},                  # Extract-Solve library
    "AR": {"entity_mode": "none"},                  # Extract-Solve library, recalled / router
    "A6": {"entity_mode": "none"},                  # Formulate-Solve tree
    # Program-Solve family. program_open_book gives BOTH formula and gold variables.
    "E4": {"program_open_book": True, "entity_mode": "gold", "formula_present": True},   # Program-Solve
    "E4R": {"program_open_book": True, "entity_mode": "gold", "formula_present": True,
            "program_repair_attempts": 1},  # Program-Solve + repair (#171)
    "E5": {"program_open_book": True, "entity_mode": "gold", "formula_present": True},   # + syntax
    "E5R": {"program_open_book": True, "entity_mode": "gold", "formula_present": True,
            "program_repair_attempts": 1},  # + syntax + repair
    "E1": {"program_open_book": False, "entity_mode": "none", "formula_present": False}, # Blind
    "E1V": {"program_open_book": False, "entity_mode": "none", "formula_present": False},# Blind + vote
    "E1R": {"program_open_book": False, "entity_mode": "none", "formula_present": False},# Blind + repair
    "E1RV": {"program_open_book": False, "entity_mode": "none", "formula_present": False},
    # Formula/variable decomposition arms: exactly one of the two supplied.
    "E1F": {"formula_present": True, "entity_mode": "none"},   # formula given, entities extracted
    "E1E": {"entity_mode": "gold", "formula_present": False},  # entities given, formula recalled
}


def _norm(series):
    """CSV cells come back as bare strings ('True'/'False'/'gold'/'none'); fold to
    a lowercase string so a bool or str expectation compares the same way."""
    return series.astype(str).str.strip().str.lower()


def assert_arm_config(df, arm, source=""):
    """Verify a run's per-case rows match the arm its directory claims to be.

    `arm` may carry a suffix (e.g. 'A5_250word_ablation'); the base code before the
    first '_' selects the expected config. Raises AssertionError, in the same style
    as outcome_taxonomy.assert_reconciles, naming the arm and the offending column
    and dumping the distinct (run_id, value) rows. Returns the number of invariants
    actually checked (0 when the arm has no expected config or no column is present).
    """
    base = str(arm).split('_')[0]
    expected = ARM_EXPECTED_CONFIG.get(base)
    if not expected:
        return 0
    checked = 0
    where = f" in {source}" if source else ""
    for col, want in expected.items():
        if col not in df.columns:
            continue
        checked += 1
        target = ("true" if want else "false") if isinstance(want, bool) else str(want).lower()
        observed = _norm(df[col])
        bad = observed != target
        if bool(bad.any()):
            id_cols = [c for c in ("run_id", col) if c in df.columns]
            offenders = df.loc[bad, id_cols].drop_duplicates()
            raise AssertionError(
                f"arm {arm!r}{where}: column {col!r} should be {want!r} for every row "
                f"(this is how {base}'s definition is verified against its run), but "
                f"{int(bad.sum())} row(s) disagree:\n{offenders.to_string(index=False)}"
            )
    return checked


def find_leaf(arms_root: Path, arm: str, leaf: str, method: Optional[str] = None) -> Optional[Path]:
    method = method or ARM_METHODS.get(arm)
    if method is None:
        raise SystemExit(f"unknown arm {arm}; pass --solver-method")
    pattern = f"{arm}/*/*/*/{method}/*/{leaf}"
    for directory in sorted(arms_root.glob(pattern)):
        if directory.is_dir() and "quarantine" not in directory.parts and seed_files(str(directory)):
            return directory
    return None


def load_seed(directory: Path, seed: int) -> pd.DataFrame:
    for path in seed_files(str(directory)):
        frame = pd.read_csv(path)
        if int(frame["seed"].iloc[0]) == seed:
            if frame["id"].duplicated().any():
                frame = frame.drop_duplicates(subset="id", keep="first")
            return frame.set_index("id")
    raise SystemExit(f"seed {seed} not found under {directory}")


def bucket(status: str, correct: bool) -> str:
    if status in OUT_OF_SCOPE_STATUSES:
        return "out_of_scope"
    if status in NO_NUMBER_STATUSES:
        return "no_number"
    if status == COMPUTED_STATUS or status == "":
        return "correct" if correct else "computed_wrong"
    return f"other:{status}"


def bucket_table(frame: pd.DataFrame) -> pd.DataFrame:
    statuses = frame.get("tool_status", pd.Series("", index=frame.index)).fillna("").astype(str)
    correct = frame["is_correct"].astype(bool)
    buckets = [bucket(s, c) for s, c in zip(statuses, correct)]
    counts = pd.Series(buckets).value_counts()
    table = pd.DataFrame({"cases": counts, "share": (counts / len(frame)).round(3)})
    table.index.name = "bucket"
    return table


def per_calculator(solver: pd.DataFrame, a5: Optional[pd.DataFrame]) -> pd.DataFrame:
    statuses = solver.get("tool_status", pd.Series("", index=solver.index)).fillna("").astype(str)
    grouped = solver.assign(_status=statuses).groupby("calculator_name")
    table = grouped.agg(
        n=("is_correct", "size"),
        solver_acc=("is_correct", "mean"),
        computed=("_status", lambda s: (s == COMPUTED_STATUS).mean()),
    )
    if a5 is not None:
        shared = a5.index.intersection(solver.index)
        table["a5_acc"] = a5.loc[shared].groupby("calculator_name")["is_correct"].mean()
    return table.sort_values("solver_acc").round(2)


def reference_losses(solver: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    shared = solver.index.intersection(reference.index)
    lost = solver.loc[shared][
        reference.loc[shared, "is_correct"].astype(bool).values
        & ~solver.loc[shared, "is_correct"].astype(bool).values
    ]
    return lost


def _print_examples(lost: pd.DataFrame, limit: int) -> None:
    columns = [c for c in ("formulate_formula_text", "formulate_variables_json", "tool_answer", "ground_truth_answer", "tool_error") if c in lost.columns]
    if not columns:
        return
    shown = lost[lost.get("tool_status", "") == COMPUTED_STATUS].head(limit)
    for _, row in shown.iterrows():
        print(f"  - {row['calculator_name']}")
        print(f"      formula: {str(row.get('formulate_formula_text', ''))[:120]}")
        print(f"      inputs:  {str(row.get('formulate_variables_json', ''))[:120]}")
        print(f"      answer:  {row.get('tool_answer', '')}  truth: {row.get('ground_truth_answer', '')}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms-root", required=True)
    parser.add_argument("--solver", default="A6")
    parser.add_argument("--solver-method", default=None, help="method name when --solver is not in the known list")
    parser.add_argument("--reference", default="A3", help="free-text arm whose wins the solver loses; '' to skip")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--leaf", default="all", help="results leaf: all, or covered_all for a --calculator-subset covered run")
    parser.add_argument("--reference-leaf", default="all")
    parser.add_argument("--covered-only", action="store_true", help="restrict every table to A5's covered calculators")
    parser.add_argument("--examples", type=int, default=4)
    parser.add_argument("--out", default=None, help="directory for CSV copies of the tables")
    args = parser.parse_args(argv)

    root = Path(args.arms_root)
    solver_dir = find_leaf(root, args.solver, args.leaf, args.solver_method)
    if solver_dir is None:
        raise SystemExit(f"no results for {args.solver} under {root} (leaf {args.leaf})")
    solver = load_seed(solver_dir, args.seed)

    a5_dir = find_leaf(root, "A5", args.reference_leaf)
    a5 = load_seed(a5_dir, args.seed) if a5_dir else None
    covered_ids = None
    if a5 is not None:
        covered_ids = a5.index[a5["tool_supported"].astype(str).str.lower() == "true"]
    if args.covered_only:
        if covered_ids is None:
            raise SystemExit("--covered-only needs an A5 run to define the covered set")
        solver = solver.loc[solver.index.intersection(covered_ids)]

    print(f"solver {args.solver} seed {args.seed}: {len(solver)} cases from {solver_dir}")
    print(f"accuracy {solver['is_correct'].mean():.4f}")
    if covered_ids is not None and not args.covered_only:
        on = solver.index.isin(covered_ids)
        print(f"  covered {on.sum()}: {solver.loc[on, 'is_correct'].mean():.4f}   uncovered {(~on).sum()}: {solver.loc[~on, 'is_correct'].mean():.4f}")

    print("\n== buckets ==")
    buckets = bucket_table(solver)
    print(buckets.to_string())
    if "tool_error" in solver.columns:
        print("\n== top tool errors ==")
        print(solver["tool_error"].fillna("").astype(str).str.slice(0, 70).value_counts().head(10).to_string())
    if "output_type" in solver.columns:
        print("\n== accuracy by output type ==")
        print(solver.groupby("output_type")["is_correct"].agg(["mean", "size"]).round(3).to_string())

    print("\n== per calculator (solver vs A5) ==")
    calc = per_calculator(solver if args.covered_only or covered_ids is None else solver.loc[solver.index.isin(covered_ids)], a5)
    print(calc.to_string())

    lost = None
    if args.reference:
        ref_dir = find_leaf(root, args.reference, args.reference_leaf)
        if ref_dir is None:
            print(f"\n(no {args.reference} run to compare against)")
        else:
            reference = load_seed(ref_dir, args.seed)
            lost = reference_losses(solver, reference)
            print(f"\n== {args.reference} right, {args.solver} wrong: {len(lost)} cases ==")
            print(lost.get("tool_status", pd.Series(dtype=str)).fillna("").value_counts().to_string())
            print(lost["calculator_name"].value_counts().head(12).to_string())
            _print_examples(lost, args.examples)

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{args.solver}_s{args.seed}_{args.leaf}"
        buckets.to_csv(out / f"{stem}_buckets.csv")
        calc.to_csv(out / f"{stem}_per_calculator.csv")
        if lost is not None:
            keep = [c for c in ("calculator_name", "tool_status", "tool_error", "formulate_formula_text", "formulate_variables_json", "tool_answer", "ground_truth_answer") if c in lost.columns]
            lost[keep].to_csv(out / f"{stem}_lost_vs_{args.reference}.csv")
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
