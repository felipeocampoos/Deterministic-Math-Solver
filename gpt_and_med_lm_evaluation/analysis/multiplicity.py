"""Multiple-comparison corrections for the paper's family of paired tests.

The manuscript's Statistics paragraph says p-values are Holm-corrected, but
until this module existed there was no multiplicity correction anywhere in
the repo (`grep -riE "holm|bonferroni|benjamini|fdr|multipletests"` returned
nothing), so every reported p-value was raw. These are the two corrections
worth having: Holm for familywise error, Benjamini-Hochberg for FDR when a
family is large enough that Holm is too blunt.

Hand-rolled in numpy on purpose: this environment has no scipy and no
statsmodels, so `statsmodels.stats.multitest.multipletests` is not an option.

Both functions take raw p-values and return adjusted p-values in the SAME
order as the input, so a caller can attach them column-wise to the rows they
came from without re-sorting anything.

`family_size` exists because a family can be larger than the vector being
adjusted: the manuscript's family spans more comparisons than any single
build script emits. Passing the true family size keeps the correction honest
instead of silently correcting for only the subset one script happens to
compute. It may never be smaller than the number of p-values supplied.
"""
from __future__ import annotations

import numpy as np


def _as_pvalues(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1:
        raise ValueError(f"p-values must be 1-D, got shape {p.shape}")
    finite = np.isfinite(p)
    if not finite.all():
        raise ValueError("p-values must all be finite (NaN rows must be dropped first)")
    if ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("p-values must lie in [0, 1]")
    return p


def _resolve_family_size(n: int, family_size: int | None) -> int:
    if family_size is None:
        return n
    family_size = int(family_size)
    if family_size < n:
        raise ValueError(
            f"family_size={family_size} is smaller than the {n} p-values supplied; "
            "a correction cannot be applied to a family smaller than its own members"
        )
    return family_size


def holm(pvalues, family_size: int | None = None) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values, input order preserved.

    Sort ascending, scale p_(i) by (m - i + 1), then enforce monotonicity by
    running a cumulative maximum down the sorted list, and clip at 1. Comparing
    the result against alpha is equivalent to the classic step-down procedure
    and controls the familywise error rate under arbitrary dependence.

    With `family_size` (m) larger than `len(pvalues)`, the supplied p-values are
    treated as the m smallest members of the family, which is the correct
    reading when the omitted members are the ones that did not reach
    significance: the multipliers are then (m - i + 1) for i = 1..len(pvalues).
    """
    p = _as_pvalues(pvalues)
    n = p.size
    if n == 0:
        return p.copy()
    m = _resolve_family_size(n, family_size)

    order = np.argsort(p, kind="mergesort")
    ranks = np.arange(1, n + 1, dtype=float)
    scaled = (m - ranks + 1.0) * p[order]
    adjusted_sorted = np.minimum(np.maximum.accumulate(scaled), 1.0)

    out = np.empty(n, dtype=float)
    out[order] = adjusted_sorted
    return out


def benjamini_hochberg(pvalues, family_size: int | None = None) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values (q-values), input order preserved.

    Sort ascending, scale p_(i) by m / i, then enforce monotonicity with a
    reverse cumulative minimum, and clip at 1. Controls the false discovery
    rate under independence or positive regression dependence.
    """
    p = _as_pvalues(pvalues)
    n = p.size
    if n == 0:
        return p.copy()
    m = _resolve_family_size(n, family_size)

    order = np.argsort(p, kind="mergesort")
    ranks = np.arange(1, n + 1, dtype=float)
    scaled = (m / ranks) * p[order]
    # Step-up: walk from the largest p down, keeping the running minimum.
    adjusted_sorted = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)

    out = np.empty(n, dtype=float)
    out[order] = adjusted_sorted
    return out


ADJUSTERS = {"holm": holm, "benjamini_hochberg": benjamini_hochberg}


def adjust(pvalues, method: str = "holm", family_size: int | None = None) -> np.ndarray:
    """Dispatch to `holm` or `benjamini_hochberg` by name."""
    try:
        fn = ADJUSTERS[method]
    except KeyError:
        raise ValueError(
            f"unknown correction {method!r}; expected one of {sorted(ADJUSTERS)}"
        ) from None
    return fn(pvalues, family_size=family_size)
