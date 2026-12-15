"""The paired comparison the solver claim rests on: a solver arm against
Open-book, on case identity, per family.

Open-book is handed the formula and does the arithmetic itself. The program
arm is handed the same formula and the same gold entities and writes code that
a general sandbox executes; no calculator function is looked up and no clinical
constant lives in our code. The claim is that the second matches the first, so
the test has to be paired (same cases, same seeds) and has to report the
discordant pairs, not two independent accuracies.

Reports, per family: both accuracies, the difference in points, the discordant
counts, an exact McNemar p (binomial on the discordant pairs, no continuity
fudge), and a bootstrap CI over cases for the difference. With more than one
seed the per-seed differences are averaged and the CI resamples cases within
seed. Extract-Solve is printed alongside as the hardcoded-calculator ceiling,
never as the comparator: it is given the calculator's identity and runs a
hand-written formula, so it answers a different question.

Usage:
  python analysis/solver_vs_openbook.py \
      --family qwen=output/experiments/medcalc_bench_decomp_ladder_qwen \
      --family qwen32b=output/experiments/medcalc_bench_decomp_ladder_qwen32b \
      --solver E4 --reference A3 --leaf covered_all [--out CSV]
"""
from __future__ import annotations

import argparse
import glob
import random
import sys
from math import comb
from pathlib import Path

import pandas as pd

_ANALYSIS_DIR = Path(__file__).resolve().parent
if str(_ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_DIR))

# The arm to method map is kept in one place so the three analysis scripts
# cannot drift apart again.
from formulate_failure_buckets import ARM_METHODS  # noqa: E402


def exact_mcnemar_p(wins: int, losses: int) -> float:
    """Two-sided binomial test on the discordant pairs."""
    total = wins + losses
    if total == 0:
        return 1.0
    smaller = min(wins, losses)
    tail = sum(comb(total, i) for i in range(smaller + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def load_arm(root: str, arm: str, leaf: str) -> pd.DataFrame:
    method = ARM_METHODS.get(arm, "")
    pattern = f"{root}/{arm}/test/*/*/{method}/*/{leaf}/results_*.csv"
    paths = [p for p in sorted(glob.glob(pattern)) if "quarantine" not in p]
    if not paths and leaf != "all":
        # A reference run over the full 1,100 pairs with a covered-subset
        # solver run on case id; the join below keeps the intersection.
        pattern = f"{root}/{arm}/test/*/*/{method}/*/all/results_*.csv"
        paths = [p for p in sorted(glob.glob(pattern)) if "quarantine" not in p]
    if not paths:
        raise SystemExit(f"no results for {arm} under {root} (leaf {leaf})")
    frames = []
    for path in paths:
        frame = pd.read_csv(path, usecols=["id", "seed", "is_correct", "calculator_name"])
        frames.append(frame)
    joined = pd.concat(frames, ignore_index=True)
    return joined.drop_duplicates(subset=["seed", "id"], keep="last")


def bootstrap_ci(paired: pd.DataFrame, draws: int, seed: int = 0) -> tuple[float, float]:
    """Resample case ids, keeping every seed of a case together."""
    rng = random.Random(seed)
    ids = sorted(paired["id"].unique())
    by_id = {case_id: group for case_id, group in paired.groupby("id")}
    diffs = []
    for _ in range(draws):
        picked = [by_id[ids[rng.randrange(len(ids))]] for _ in range(len(ids))]
        sample = pd.concat(picked, ignore_index=True)
        diffs.append((sample["solver"].mean() - sample["reference"].mean()) * 100)
    diffs.sort()
    lower = diffs[int(0.025 * len(diffs))]
    upper = diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))]
    return lower, upper


def compare(root: str, solver: str, reference: str, leaf: str, ceiling: str, draws: int) -> dict:
    left = load_arm(root, solver, leaf)
    right = load_arm(root, reference, leaf)
    merged = left.merge(right, on=["id", "seed"], suffixes=("_solver", "_reference"))
    if merged.empty:
        raise SystemExit(f"{solver} and {reference} share no (id, seed) under {root}")
    paired = pd.DataFrame(
        {
            "id": merged["id"],
            "seed": merged["seed"],
            "solver": merged["is_correct_solver"].astype(bool),
            "reference": merged["is_correct_reference"].astype(bool),
        }
    )
    wins = int((paired["solver"] & ~paired["reference"]).sum())
    losses = int((~paired["solver"] & paired["reference"]).sum())
    row = {
        "n_cases": int(paired["id"].nunique()),
        "n_seeds": int(paired["seed"].nunique()),
        "solver_acc": round(paired["solver"].mean() * 100, 2),
        "reference_acc": round(paired["reference"].mean() * 100, 2),
        "diff_pp": round((paired["solver"].mean() - paired["reference"].mean()) * 100, 2),
        "solver_only": wins,
        "reference_only": losses,
        "mcnemar_p": round(exact_mcnemar_p(wins, losses), 4),
    }
    low, high = bootstrap_ci(paired, draws)
    row["ci_low"], row["ci_high"] = round(low, 2), round(high, 2)
    try:
        ceiling_frame = load_arm(root, ceiling, leaf)
        shared = ceiling_frame.merge(paired[["id", "seed"]], on=["id", "seed"])
        row["ceiling_acc"] = round(shared["is_correct"].astype(bool).mean() * 100, 2)
    except SystemExit:
        row["ceiling_acc"] = float("nan")
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", action="append", required=True, help="name=path/to/arms_root, repeatable")
    parser.add_argument("--solver", default="E4")
    parser.add_argument("--reference", default="A3")
    parser.add_argument("--ceiling", default="A5", help="hardcoded-calculator arm, reported as context only")
    parser.add_argument("--leaf", default="covered_all")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    rows = {}
    for entry in args.family:
        if "=" not in entry:
            raise SystemExit(f"--family wants name=path, got {entry}")
        name, root = entry.split("=", 1)
        rows[name] = compare(root, args.solver, args.reference, args.leaf, args.ceiling, args.bootstrap)
    table = pd.DataFrame(rows).T
    table.index.name = "family"
    print(f"{args.solver} against {args.reference}, paired on case identity, leaf {args.leaf}")
    print(table.to_string())
    print(
        f"\n{args.ceiling} is the hardcoded-calculator ceiling, printed for context only:"
        f" it is given the calculator identity and runs a hand-written formula."
    )
    if args.out:
        table.to_csv(args.out)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
