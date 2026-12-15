"""Read-out for the gpt-oss-120b E4 rerun at a larger program-token budget (#234).

  python analysis/gptoss_e4_cap_rerun.py [out_csv]      (run from gpt_and_med_lm_evaluation/)

The committed E4 (output/experiments/medcalc_bench_decomp_ladder_gptoss/E4) ran at
--tool-program-max-tokens 2048, and 267 of its 270 blank rows end with finish_reason=length. This
rerun changes only that flag, to 8192, with the same note budget, gold entities, --max-tokens 4096
and --tool-extraction-max-tokens 4096. It ran at commit 8962a22; the committed E4 ran at 5777f61. The
runner differences between them are inert here (the extra-formulas hook, unset, and the local-dataset
output path, unused for the Hub dataset) and the formula catalogue is the same at both. The serving stack also changed (vLLM 0.26.0 to 0.28.0, torch
2.11.0 to 2.13.0, transformers 4.41.2 to 5.16.1, openai client 2.20.0 to 3.6.0, Python 3.12.3 to
3.12.14), so one calibration seed (42) repeats E4 at 2048 on the new stack.

A3w250_cat2 is the 250-word Open-book arm rerun on the current formula catalogue (the August A3 used an older
catalogue, so its contrasts with the later arms cross catalogues); it is optional, like E1_p8192. A3full_rule is a check: the whole-note Open-book arm rerun under the empty-response rule on
vLLM 0.28.0, the stack of the 8,192-token program arms; also optional. A3full (#234) stays the comparator.

Writes e4_p8192_gaps.csv and e4_p8192_arms.csv next to the output path (default
output/experiments/gptoss_programsolve/). Arm identity is read from each CSV's own entity_mode.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import as_frame, paired_gap  # noqa: E402

EXP = Path("output/experiments")
ARMS = {  # name: (root, arm, expected entity_mode, expected seeds)
    "E4_p8192": (EXP / "medcalc_bench_decomp_ladder_gptoss_e4_p8192", "E4", "gold", 5),
    "E4_p2048": (EXP / "medcalc_bench_decomp_ladder_gptoss", "E4", "gold", 5),
    "E1": (EXP / "medcalc_bench_decomp_ladder_gptoss", "E1", "none", 5),
    "A3full": (EXP / "medcalc_bench_decomp_ladder_gptoss_a3_fullnote", "A3", "gold", 5),
    "E4_p2048_vllm028": (EXP / "medcalc_bench_decomp_ladder_gptoss_e4_p2048_vllm028", "E4", "gold", 1),
    "E1_p8192": (EXP / "medcalc_bench_decomp_ladder_gptoss_e1_p8192", "E1", "none", 5),
    "A3w250_cat2": (EXP / "medcalc_bench_decomp_ladder_gptoss_a3_w250_cat2", "A3", "gold", 5),
    "A3full_rule": (EXP / "medcalc_bench_decomp_ladder_gptoss_a3_fullnote_rule", "A3", "gold", 5),
}
OPTIONAL = {"E1_p8192", "A3w250_cat2", "A3full_rule"}  # read when the five files are present; contrasts are skipped otherwise
COLS = ["id", "seed", "is_correct", "calculator_name", "category", "raw_prediction", "entity_mode", "finish_reason"]
# (solver, reference, restrict to seed 42, what it measures)
PAIRS = [
    ("E4_p8192", "A3full", False, "matched headline: Program-Solve minus Open-book arithmetic, whole note"),
    ("E4_p8192", "E4_p2048", False, "what the 2048 program-token cap cost"),
    ("E1", "E4_p8192", False, "blind minus formula-given Program-Solve"),
    ("E4_p2048_vllm028", "E4_p2048", True, "serving stack (vLLM, torch, transformers, openai client, Python), new minus committed, same flags, seed 42"),
    ("E1_p8192", "E4_p8192", False, "blind minus formula-given Program-Solve at the same 8192 program-token budget and serving stack"),
    ("E1_p8192", "E1", False, "what the 4096 program-token cap cost the blind arm (also crosses the serving stack)"),
    ("A3full", "A3w250_cat2", False, "what a 250-word note costs Open-book arithmetic, both on the current formula catalogue"),
    ("E4_p8192", "A3w250_cat2", False, "Program-Solve minus Open-book arithmetic at a 250-word note, both on the current formula catalogue"),
    ("A3full_rule", "A3full", False, "whole-note Open-book arithmetic rerun under the empty-response rule on vLLM 0.28.0, minus the #234 arm (vLLM 0.26.0): rule and serving stack together"),
    ("E4_p8192", "A3full_rule", False, "check on one serving stack and one rule: Program-Solve minus the rerun whole-note Open-book arm"),
    ("E1_p8192", "A3full_rule", False, "Blind Program-Solve minus whole-note Open-book arithmetic, one serving stack and one rule"),
    ("A3full_rule", "A3w250_cat2", False, "what a 250-word note costs Open-book arithmetic, one rule and one serving stack"),
]


def load_arm(name: str) -> pd.DataFrame:
    root, arm, mode, n_seeds = ARMS[name]
    files = sorted(f for f in glob.glob(f"{root}/{arm}/test/*/*/*/*/all/results_*.csv") if "backup" not in f)
    if len(files) != n_seeds:
        raise FileNotFoundError(f"{name}: expected {n_seeds} results files, found {len(files)}")
    frames = []
    for f in files:
        raw = pd.read_csv(f, usecols=lambda c: c in COLS)
        modes = set(raw["entity_mode"].astype(str))
        if modes != {mode}:
            raise ValueError(f"{f}: entity_mode {sorted(modes)}, expected {mode}")
        frames.append(raw)
    df = pd.concat(frames).drop_duplicates(["seed", "id"], keep="last")
    df["is_correct"] = df["is_correct"].astype(str) == "True"
    return df


def summarize(name: str, df: pd.DataFrame) -> dict:
    p = df["raw_prediction"]
    blank = p.isna() | (p.astype(str).str.strip() == "")
    fr = df["finish_reason"].astype(str) if "finish_reason" in df else pd.Series("", index=df.index)
    return dict(arm=name, n_rows=len(df), n_seeds=df.seed.nunique(), acc_pp=100 * df.is_correct.mean(),
                blank_rate=float(blank.mean()), length_finishes=int((fr == "length").sum()))


def compute(arms: dict[str, pd.DataFrame], draws: int = 10000) -> tuple[pd.DataFrame, pd.DataFrame]:
    acc = pd.DataFrame([summarize(k, v) for k, v in arms.items()])
    rows = []
    for solver, ref, s42, what in PAIRS:
        if solver not in arms or ref not in arms:
            continue
        a, b = arms[solver], arms[ref]
        if s42:
            a, b = a[a.seed == 42], b[b.seed == 42]
        g = paired_gap(as_frame(a), as_frame(b), draws=draws, seed=0)
        rows.append(dict(contrast=f"{solver} - {ref}", seeds="42" if s42 else "42-46", measures=what,
                         n_calc=g["n_calc"], n_cases=g["n_cases"], solver_acc_pp=g["solver_acc"],
                         ref_acc_pp=g["ref_acc"], diff_pp=g["diff_pp"], case95_pp=g["case95"],
                         cluster95_pp=g["cluster95"], perm_p=g["perm_p"]))
    return acc, pd.DataFrame(rows)


def main(argv=None) -> int:
    out = Path((argv or sys.argv[1:] or ["output/experiments/gptoss_programsolve/e4_p8192_gaps.csv"])[0])
    arms = {}
    for k in ARMS:
        try:
            arms[k] = load_arm(k)
        except FileNotFoundError:
            if k not in OPTIONAL:
                raise
    acc, gaps = compute(arms)
    out.parent.mkdir(parents=True, exist_ok=True)
    gaps.to_csv(out, index=False, float_format="%.6g")
    acc.to_csv(out.with_name("e4_p8192_arms.csv"), index=False, float_format="%.6g")
    print(acc.to_string(index=False))
    print(gaps.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
