"""gpt-oss-120b Program-Solve gaps (#56): E4 and E1 against the two ladder open-book (A3) runs, the flat open-book run
and the flat one-shot arm (OS).

  python analysis/gptoss_programsolve_gaps.py [out_csv]        (run from gpt_and_med_lm_evaluation/)

E4, E1 and A3w250 live in output/experiments/medcalc_bench_decomp_ladder_gptoss/{E4,E1,A3}. There are two ladder
open-book runs, both with gold entities (entity_mode=gold) and 4,096 output tokens, differing only in the note budget:

  A3w250   the 250-word note, from the gpt-oss ladder (PR #232, 3 Sep). This is the budget of the gpt-4.1-nano ladder.
  A3full   the whole note (--max-case-words 0), run for this PR in output/experiments/
           medcalc_bench_decomp_ladder_gptoss_a3_fullnote. This is the budget of the Qwen, Qwen-32B, Mistral and Phi
           ladders, so E4 - A3full is the contrast that lines up with those families.

They are kept in separate directories on purpose: the paired-stats loaders keep one file per seed, and a second set
in the A3w250 directory would silently replace the merged one. A3flat and OS are the older flat runs under
output/experiments/medcalc_bench for openai_gpt-oss-120b; the flat open-book arm has no gold entities (the model
extracts the values itself), so contrasts against it are not matched and are kept for context. Every interval is
paper_paired_stats.paired_gap (calculator-cluster bootstrap, 10,000 draws, joined on (id, seed)).

Writes gaps.csv and arm_accuracy.csv next to the output path (default output/experiments/gptoss_programsolve/).
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_paired_stats import as_frame, paired_gap  # noqa: E402
from results_glob import seed_files  # noqa: E402

COLS = ["id", "seed", "is_correct", "calculator_name", "category", "raw_prediction"]
FLAT = Path("output/experiments/medcalc_bench/test/openai_compatible/free_text")
LADDER = Path("output/experiments/medcalc_bench_decomp_ladder_gptoss")
LADDER_FULLNOTE = Path("output/experiments/medcalc_bench_decomp_ladder_gptoss_a3_fullnote")
ENTITY_MODE = {"A3": "gold", "E4": "gold", "E1": "none"}      # what the CSV's own entity_mode column must say
# (solver, reference, matched). Matched = same entity access on both sides; it says nothing about the formula text.
PAIRS = [("E4", "A3full", True), ("E1", "A3full", True), ("E4", "A3w250", True), ("E1", "A3w250", True),
         ("E1", "E4", False), ("A3full", "A3w250", True),
         ("E4", "A3flat", False), ("E1", "A3flat", False), ("E4", "OS", False)]


def blank_rate(df: pd.DataFrame) -> float:
    p = df["raw_prediction"]
    return float((p.isna() | (p.astype(str).str.strip() == "")).mean())


def _finish(frames: list[pd.DataFrame]) -> pd.DataFrame:
    df = pd.concat(frames).drop_duplicates(["seed", "id"], keep="last")
    df["is_correct"] = df["is_correct"].astype(str) == "True"
    return df


def flat_arm(method: str) -> pd.DataFrame:
    d = FLAT / method / "openai_gpt-oss-120b" / "all"
    return _finish([pd.read_csv(f, usecols=COLS) for f in seed_files(str(d))])


def ladder_arm(arm: str, root: Path = LADDER) -> pd.DataFrame:
    files = sorted(f for f in glob.glob(f"{root}/{arm}/test/*/*/*/*/all/results_*.csv") if "backup" not in f)
    if len(files) != 5:
        raise FileNotFoundError(f"{arm}: expected 5 results files, found {len(files)}")
    frames = []
    for f in files:
        raw = pd.read_csv(f)
        modes = set(raw["entity_mode"].astype(str))
        if modes != {ENTITY_MODE[arm]}:  # the CSV's own columns, not the manifest, decide what an arm is
            raise ValueError(f"{f}: entity_mode {sorted(modes)} but {arm} should be {ENTITY_MODE[arm]}")
        frames.append(raw[COLS])
    return _finish(frames)


# A3w250 is the 3 Sep ladder run, on the pre-audit formula catalogue (commit 76b63d7, 77 texts, fingerprint
# 89408a8559ad; 33 of the 55 calculators' texts changed on 5 and 6 Sep). E4, E1 and A3full ran on the audited one
# (83 texts, 44da838a4e51). A pair with A3w250 on one side therefore differs in the formula the model is shown as
# well as in the note: its rows are flagged `cross_catalogue` and carry no reading (#234, #241). A3flat is the 9 Aug
# flat open-book run (`medcalc_open_book`), also before the audit, so it is flagged the same way (review by sebasmos).
CROSS_CATALOGUE_ARMS = {"A3w250", "A3flat"}


def is_cross_catalogue(solver: str, ref: str) -> bool:
    return (solver in CROSS_CATALOGUE_ARMS) != (ref in CROSS_CATALOGUE_ARMS)


def compute(arms: dict[str, pd.DataFrame], draws: int = 10000) -> tuple[pd.DataFrame, pd.DataFrame]:
    acc = pd.DataFrame([dict(arm=k, n_rows=len(v), n_seeds=v.seed.nunique(), acc_pp=100 * v.is_correct.mean(),
                             blank_rate=blank_rate(v)) for k, v in arms.items()])
    rows = []
    for solver, ref, matched in PAIRS:
        g = paired_gap(as_frame(arms[solver]), as_frame(arms[ref]), draws=draws, seed=0)
        rows.append(dict(contrast=f"{solver} - {ref}", matched=matched, cross_catalogue=is_cross_catalogue(solver, ref),
                         n_calc=g["n_calc"], n_cases=g["n_cases"],
                         solver_acc_pp=g["solver_acc"], ref_acc_pp=g["ref_acc"], diff_pp=g["diff_pp"],
                         case95_pp=g["case95"], cluster95_pp=g["cluster95"], perm_p=g["perm_p"]))
    return acc, pd.DataFrame(rows)


def main(argv=None) -> int:
    out = Path((argv or sys.argv[1:] or ["output/experiments/gptoss_programsolve/gaps.csv"])[0])
    arms = {"E4": ladder_arm("E4"), "E1": ladder_arm("E1"), "A3full": ladder_arm("A3", LADDER_FULLNOTE),
            "A3w250": ladder_arm("A3"), "A3flat": flat_arm("medcalc_open_book"), "OS": flat_arm("one_shot_cot")}
    acc, gaps = compute(arms)
    out.parent.mkdir(parents=True, exist_ok=True)
    gaps.to_csv(out, index=False, float_format="%.6g")
    acc.to_csv(out.with_name("arm_accuracy.csv"), index=False, float_format="%.6g")
    print(acc.to_string(index=False))
    print(gaps.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
