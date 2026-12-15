"""Prompt-identity check for the placebo formula modes (issue #42).

For every case of the test set, the open-book prompt of each placebo mode must differ from the `correct` prompt only
inside the "Calculator formula:" block: the instruction, the entities, the patient note and the question must be
byte-identical, and the injected block must be exactly what render_formula returns. It also counts how many prompt
hashes equal the `correct` arm's (they must all differ, except calculators whose formula a mode leaves unchanged,
which are named).

  python analysis/placebo_prompt_identity.py [--cases-csv PATH] [--out output/experiments/medcalc_placebo/prompt_identity.csv]

Cases come from any committed results CSV of the 1,100-case test set (case_text, question, relevant_entities,
calculator_name, output_type are read from its own columns), by default the Qwen ladder A3 seed 42 file. Run from
gpt_and_med_lm_evaluation/. Zero model calls.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import calculator_formulas as cf  # noqa: E402
import run_medcalc_bench_free_text as harness  # noqa: E402

DEFAULT_CASES = "output/experiments/medcalc_bench_decomp_ladder_qwen/A3/test/*/*/*/*/all/results_*_s42.csv"
MAX_CASE_WORDS = 250
BLOCK = "Calculator formula:\n"


def prompt(row, mode: str, seed: int) -> str:
    return harness.build_open_book_prompt(
        case_text=str(row.case_text), question=str(row.question), output_type=str(row.output_type),
        relevant_entities=str(row.relevant_entities), max_case_words=MAX_CASE_WORDS,
        calculator_name=str(row.calculator_name), formula_mode=mode, formula_mapping_seed=seed)


def split_block(text: str, formula: str) -> tuple[str, str]:
    """(prompt with the formula block removed, the formula block) so two prompts can be compared outside it."""
    block = f"{BLOCK}{formula}\n\n"
    assert text.count(block) == 1, "the formula block must appear exactly once"
    return text.replace(block, ""), block


def check(cases: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rows = []
    for mode in (m for m in cf.FORMULA_MODES if m != "correct"):
        same_hash, outside_changed, wrong_block, unchanged = 0, 0, 0, []
        for row in cases.itertuples():
            base = prompt(row, "correct", seed)
            text, prov = cf.render_formula(str(row.calculator_name), mode, seed)
            other = prompt(row, mode, seed)
            base_out, _ = split_block(base, cf.get_formula(str(row.calculator_name)))
            other_out, block = split_block(other, text)
            outside_changed += base_out != other_out
            wrong_block += block != f"{BLOCK}{text}\n\n"
            if harness.stable_text_hash(base) == harness.stable_text_hash(other):
                same_hash += 1
                unchanged.append(str(row.calculator_name))
        rows.append(dict(mode=mode, n_cases=len(cases), prompt_hash_equal_to_correct=same_hash,
                         calculators_left_unchanged=";".join(sorted(set(unchanged))),
                         cases_with_text_changed_outside_the_block=outside_changed, cases_with_wrong_block=wrong_block))
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases-csv", default=None)
    ap.add_argument("--out", default="output/experiments/medcalc_placebo/prompt_identity.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    path = args.cases_csv or sorted(f for f in glob.glob(DEFAULT_CASES) if "backup" not in f)[0]
    cases = pd.read_csv(path, usecols=["id", "case_text", "question", "output_type", "relevant_entities", "calculator_name"])
    assert len(cases) == 1100 and cases.id.is_unique, "expected the 1,100 unique test cases"
    result = check(cases, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 60)
    print(result.to_string(index=False))
    bad = result[(result.cases_with_text_changed_outside_the_block > 0) | (result.cases_with_wrong_block > 0)]
    if len(bad):
        raise SystemExit("prompt identity violated for: " + ", ".join(bad["mode"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
