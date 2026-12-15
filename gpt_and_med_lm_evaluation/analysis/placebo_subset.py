"""The pre-specified 20-calculator subset for the sibling_wrong mapping-seed sensitivity (issue #42).

A conclusion that holds for one arbitrary sibling mapping is not a conclusion, so sibling_wrong is repeated under
three mapping seeds on a fixed subset. The subset is drawn once, here, with a fixed seed, before any run:
the two `dosage` calculators are excluded (their sibling is forced, so the mapping seed cannot change it) and the
other 53 are sampled with proportional quotas per category (largest remainder, ties by category name).

  python analysis/placebo_subset.py [--out output/experiments/medcalc_placebo/mapping_subset.csv]
Run from gpt_and_med_lm_evaluation/. Zero model calls.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import calculator_formulas as cf  # noqa: E402

SUBSET_SEED = 20261107
SUBSET_SIZE = 20
EXCLUDED_CATEGORY = "dosage"


def quotas(counts: dict[str, int], size: int) -> dict[str, int]:
    total = sum(counts.values())
    exact = {c: size * n / total for c, n in counts.items()}
    base = {c: math.floor(v) for c, v in exact.items()}
    extra = size - sum(base.values())
    for c in sorted(counts, key=lambda c: (-(exact[c] - base[c]), c))[:extra]:
        base[c] += 1
    return base


def draw() -> pd.DataFrame:
    cats = cf.calculator_categories()
    pool: dict[str, list[str]] = {}
    for name, cat in sorted(cats.items()):
        if cat != EXCLUDED_CATEGORY:
            pool.setdefault(cat, []).append(name)
    rng = random.Random(SUBSET_SEED)
    rows = []
    for cat, quota in sorted(quotas({c: len(v) for c, v in pool.items()}, SUBSET_SIZE).items()):
        for name in sorted(rng.sample(pool[cat], quota)):
            rows.append(dict(calculator=name, category=cat))
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="output/experiments/medcalc_placebo/mapping_subset.csv")
    args = ap.parse_args(argv)
    subset = draw()
    assert len(subset) == SUBSET_SIZE and subset.calculator.is_unique
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(args.out, index=False)
    print(subset.category.value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
