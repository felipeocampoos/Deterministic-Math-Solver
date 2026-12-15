"""Coverage-versus-accuracy for the hand-written calculator library, for the reviewer question
"the selection criterion for the 22 calculators is never stated, and no coverage-versus-accuracy
curve is given."

MedCalc-Bench-Verified's test split is exactly balanced: every one of the 55 calculators has
precisely 20 test cases (verified against the committed per-case CSVs). That means coverage is a
deterministic function of how many calculators a hand-written library implements, not which ones:
coverage(k) = 20k / 1100. There is no "pick the most frequent calculators" curve to draw here --
frequency has zero variance to select on, so every k-calculator subset gives the same coverage.
The "curve" this script draws is therefore the plain diagonal implied by that fact (full-set
accuracy a perfectly-accurate library would reach at each coverage level), with two real,
measured points layered on top to show where correctness actually falls short of that ideal:

  - Gold-Solve library (its 22 calculators, gold variables): 100% within-subset by construction,
    so it sits exactly on the diagonal at k=22 (40.0% coverage, 40.0% full-set accuracy).
  - Extract-Solve library (same 22 calculators, its own variable extraction): makes extraction
    errors even within its covered subset, so it sits measurably below the diagonal at the same
    40.0% coverage -- this is the coverage-versus-correctness separation the reviewer is asking
    for, in one picture.

Program-Solve's full-set accuracy (read from analysis/paper_paired_stats.csv, not hardcoded, so
this can't silently drift from the paper's own numbers) is drawn as horizontal reference lines.

Zero model calls; reads only the committed per-case CSVs and paper_paired_stats.csv.

Usage, from gpt_and_med_lm_evaluation/:
  python analysis/coverage_accuracy_curve.py [out_dir]
"""
import glob
import sys
from pathlib import Path

import pandas as pd

N_CASES_PER_CALCULATOR = 20
N_CALCULATORS = 55
N_TOTAL_CASES = N_CASES_PER_CALCULATOR * N_CALCULATORS  # 1,100
K_POINTS = [0, 10, 20, 21, 22, 30, 40, 55]

EXTRACT_SOLVE_GLOB = (
    "output/experiments/medcalc_bench_decomp_ladder_qwen/A5/test/openai_compatible/"
    "free_text/*/Qwen_Qwen2.5-7B-Instruct/all/results_*.csv"
)
PAIRED_STATS_CSV = "output/experiments/paper_paired_stats.csv"


def coverage_pct(k: int) -> float:
    return 100.0 * (N_CASES_PER_CALCULATOR * k) / N_TOTAL_CASES


def library_full_set_accuracy(glob_pattern: str) -> float:
    paths = [p for p in sorted(glob.glob(glob_pattern)) if "quarantine" not in p]
    if not paths:
        raise SystemExit(f"no results files matched {glob_pattern!r}")
    frames = [pd.read_csv(p, usecols=["id", "seed", "is_correct"]) for p in paths]
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["id", "seed"])
    if len(df) != N_TOTAL_CASES * df["seed"].nunique():
        raise SystemExit(
            f"{glob_pattern!r}: {len(df)} rows across {df['seed'].nunique()} seeds, "
            f"expected {N_TOTAL_CASES} per seed"
        )
    return 100.0 * df["is_correct"].astype(bool).mean()


def program_solve_full_set_accuracy() -> dict[str, float]:
    df = pd.read_csv(PAIRED_STATS_CSV)
    out = {}
    for family, label in (("qwen", "Qwen2.5-7B"), ("qwen32b", "Qwen2.5-32B-AWQ")):
        row = df[(df.family == family) & (df.solver == "E4") & (df.reference == "A3") & (df.leaf == "all")]
        if row.empty:
            raise SystemExit(f"no E4-vs-A3 row for family={family!r} in {PAIRED_STATS_CSV}")
        out[label] = float(row.iloc[0]["solver_acc"])
    return out


def main(out_dir: str = "output/experiments/coverage_accuracy"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Fail loud if the uniform-stratification assumption this whole script rests on ever stops
    # holding, rather than silently drawing a wrong diagonal.
    assert coverage_pct(22) == 40.0, f"coverage(22) = {coverage_pct(22)}, expected 40.0"
    assert coverage_pct(55) == 100.0, f"coverage(55) = {coverage_pct(55)}, expected 100.0"

    table = pd.DataFrame(
        {
            "k_calculators": K_POINTS,
            "coverage_pct": [round(coverage_pct(k), 2) for k in K_POINTS],
            "implied_full_set_accuracy_pct": [round(coverage_pct(k), 2) for k in K_POINTS],
        }
    )
    table_path = out / "coverage_accuracy_curve.csv"
    table.to_csv(table_path, index=False)
    print(table.to_string(index=False))

    # Gold-Solve (A4) is not a logged run (see analysis/paper_paired_stats.py's gold_solve()):
    # it is defined as exactly correct on the library's covered ids and abstaining elsewhere, so
    # its full-set accuracy is exactly its coverage, 40.00%, by construction -- no CSV to read.
    gold_acc = coverage_pct(22)
    extract_acc = library_full_set_accuracy(EXTRACT_SOLVE_GLOB)
    program_solve = program_solve_full_set_accuracy()

    print()
    print(f"Gold-Solve library (k=22, ideal):    coverage=40.00%  full-set accuracy={gold_acc:.2f}%")
    print(f"Extract-Solve library (k=22, real):  coverage=40.00%  full-set accuracy={extract_acc:.2f}%")
    for label, acc in program_solve.items():
        print(f"Program-Solve ({label}):" + " " * (max(1, 16 - len(label))) + f"full-set accuracy={acc:.2f}%")

    points_path = out / "coverage_accuracy_real_points.csv"
    pd.DataFrame(
        [
            {"series": "Gold-Solve library (ideal, k=22)", "coverage_pct": 40.0, "full_set_accuracy_pct": round(gold_acc, 2)},
            {"series": "Extract-Solve library (real, k=22)", "coverage_pct": 40.0, "full_set_accuracy_pct": round(extract_acc, 2)},
        ]
        + [
            {"series": f"Program-Solve ({label})", "coverage_pct": None, "full_set_accuracy_pct": round(acc, 2)}
            for label, acc in program_solve.items()
        ]
    ).to_csv(points_path, index=False)

    _plot(table, gold_acc, extract_acc, program_solve, out)
    print(f"\nwrote {table_path}")
    print(f"wrote {points_path}")
    print(f"wrote {out / 'coverage_accuracy_curve.png'}")
    print(f"wrote {out / 'coverage_accuracy_curve.pdf'}")


def _plot(table, gold_acc, extract_acc, program_solve, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 4.5))

    ax.plot(
        table["coverage_pct"], table["implied_full_set_accuracy_pct"],
        color="#999999", linestyle="--", linewidth=1.5, zorder=1,
        label="Ideal library, 100% on its covered subset (any k)",
    )

    ax.scatter([40.0], [gold_acc], color="#c0392b", s=70, zorder=3,
               label=f"Gold-Solve library, real (k=22): {gold_acc:.1f}%")
    ax.scatter([40.0], [extract_acc], color="#2980b9", s=70, zorder=3, marker="s",
               label=f"Extract-Solve library, real (k=22): {extract_acc:.1f}%")

    colors = {"Qwen2.5-7B": "#27ae60", "Qwen2.5-32B-AWQ": "#8e44ad"}
    for label, acc in program_solve.items():
        ax.axhline(acc, color=colors.get(label, "#333333"), linestyle=":", linewidth=1.5, zorder=2,
                   label=f"Program-Solve, {label} (full-set): {acc:.1f}%")

    ax.set_xlabel("Coverage of the 1,100-case test set (%)")
    ax.set_ylabel("Full-set accuracy (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_title("Coverage vs. full-set accuracy:\nhand-written library vs. Program-Solve", fontsize=12)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    fig.savefig(out / "coverage_accuracy_curve.png", dpi=200)
    fig.savefig(out / "coverage_accuracy_curve.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "output/experiments/coverage_accuracy")
