"""Shared seed-file resolution for analysis scripts.

Filenames in this repo are inconsistent about encoding the seed (some are
`results_<timestamp>_s<seed>.csv`, some are `results_<timestamp>.csv` with
no seed suffix, some are a bare `results.csv`), so seed identity must come
from each file's own `seed` column, not the filename. This extracts the
pattern already proven correct in `bootstrap_ci.py::load_multi_seed` (see
its docstring: a filename-based glob silently dropped seeds and produced a
wrong 2-of-5-seed BODHI-OS average during the cost-matched decision-gate
analysis, caught before being reported) into one place both callers can
share, and adds an explicit skip for `*.pre_datefix_backup.csv` siblings
rather than relying on alphabetical tie-break luck to exclude them.
(`glob.glob` on a non-recursive pattern never descends into a `quarantine/`
subdirectory, so a `directory`-level skip for it would be unreachable.)
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd


def seed_files(
    directory: str,
    pattern: str = "results*.csv",
    *,
    recursive: bool = False,
    refuse_blank: bool = True,
) -> list[str]:
    """Return one results CSV path per unique seed found in `directory`.

    When two files resolve to the same seed, the lexicographically-first
    candidate wins (matches `load_multi_seed`'s existing tie-break). Pass
    `recursive=True` with a `**`-containing pattern (e.g. `"**/results*.csv"`)
    to search nested provider/method/model subdirectories, as the
    decomposition-ladder scripts need -- this is also what makes the
    `quarantine/` skip below reachable, since a non-recursive glob never
    descends into a subdirectory in the first place.

    `refuse_blank=False` keeps the same pick (a healthy candidate still
    replaces a blank-heavy one) but returns a blank-heavy seed instead of
    raising when it is the only candidate. Only for callers that account for
    resources consumed rather than accuracy: a truncated run still burned its
    tokens and wall-clock.
    """
    candidates = sorted(
        f
        for f in glob.glob(str(Path(directory) / pattern), recursive=recursive)
        if "quarantine" not in Path(f).parts
        and not f.endswith(".pre_datefix_backup.csv")
    )
    # A run can complete 0-exit with a full CSV and still be worthless: on
    # gpt-5-nano the hidden reasoning tokens can consume the completion
    # budget before any visible answer is emitted, leaving 9-100% of
    # `raw_prediction` blank while every row still scores as an ordinary
    # wrong answer (#25). `chosen.setdefault` below used to hand a seed to
    # whichever file sorted first, which is how a 100%-blank, 0.00%-accuracy
    # `one_shot_cot` seed-42 file silently dragged that condition's mean from
    # 73.24 to 58.29. Same blank-rate criterion as
    # `warn_if_predictions_look_truncated` in run_medcalc_bench_free_text.py.
    BLANK_PREDICTION_WARN_RATE = 0.05

    def _is_truthy_abstained(value: object) -> bool:
        if pd.isna(value):
            return False
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"true", "1", "1.0", "yes"}

    def _blank_rate(df: pd.DataFrame) -> float:
        predictions = df.get("raw_prediction")
        if predictions is None or df.empty:
            return 0.0
        abstained_col = df.get("abstained")
        if abstained_col is not None:
            active = ~abstained_col.map(_is_truthy_abstained).astype(bool)
            predictions = predictions.loc[active]
        if predictions.empty:
            return 0.0
        blank = predictions.isna() | (predictions.astype(str).str.strip() == "")
        return float(blank.mean())

    by_seed: dict[str, str] = {}
    by_seed_blank_rate: dict[str, float] = {}
    for f in candidates:
        try:
            df = pd.read_csv(f)
        except pd.errors.ParserError:
            continue
        if "seed" not in df.columns or df.empty:
            continue
        seed_value = df["seed"].iloc[0]
        if pd.isna(seed_value):
            # A #26-class contaminated row (NaN seed) -- skip it the same
            # way an unparseable CSV is skipped, rather than let it enter
            # the returned list as the literal string "nan".
            continue
        try:
            # Canonicalize numeric seeds so "42" (int64 column) and "42.0"
            # (float64 column, e.g. after a NaN forced the dtype up) key
            # the same file instead of being treated as two different seeds.
            seed = str(int(seed_value))
        except (TypeError, ValueError):
            seed = str(seed_value)
        blank_rate = _blank_rate(df)
        if seed not in by_seed:
            by_seed[seed] = f
            by_seed_blank_rate[seed] = blank_rate
        elif by_seed_blank_rate[seed] >= BLANK_PREDICTION_WARN_RATE > blank_rate:
            # The seed's current pick is suspect and this candidate is not;
            # replace it. Otherwise keep the first-sorted candidate, matching
            # the historical tie-break when every candidate is equally
            # (un)healthy.
            by_seed[seed] = f
            by_seed_blank_rate[seed] = blank_rate
    unhealthy = sorted(
        s for s, rate in by_seed_blank_rate.items() if rate >= BLANK_PREDICTION_WARN_RATE
    )
    if unhealthy and refuse_blank:
        raise ValueError(
            f"seed_files({directory!r}): every candidate for seed(s) "
            f"{', '.join(unhealthy)} has a blank-prediction rate >= "
            f"{BLANK_PREDICTION_WARN_RATE:.0%} (e.g. {by_seed[unhealthy[0]]!r} at "
            f"{by_seed_blank_rate[unhealthy[0]]:.1%}); refusing to return it silently. "
            f"Re-run that seed with a larger --max-tokens rather than trusting this file."
        )
    return [by_seed[s] for s in sorted(by_seed)]
