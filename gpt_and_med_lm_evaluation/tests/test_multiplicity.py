"""Tests for the Holm and Benjamini-Hochberg corrections.

The manuscript claims Holm-corrected p-values; before this module there was no
multiplicity correction anywhere in the repo, so every reported p-value was
raw. Reference values below are the textbook step-down / step-up results (and
match statsmodels' `multipletests`, which is not installable here).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.multiplicity import (  # noqa: E402
    adjust,
    benjamini_hochberg,
    holm,
)


def test_holm_matches_textbook_values():
    p = [0.01, 0.04, 0.03, 0.005]
    assert holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_benjamini_hochberg_matches_textbook_values():
    p = [0.01, 0.04, 0.03, 0.005]
    assert benjamini_hochberg(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_adjusted_pvalues_come_back_in_input_order():
    p = [0.9, 0.001, 0.5]
    adj = holm(p)
    assert np.argmin(adj) == 1
    assert adj[0] >= adj[2]


def test_holm_is_monotone_in_the_sorted_p_values():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, size=25)
    adj = holm(p)
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= -1e-12)


def test_smallest_p_gets_the_full_bonferroni_multiplier():
    assert holm([0.001, 0.9, 0.9])[0] == pytest.approx(0.003)


def test_holm_never_exceeds_one():
    assert holm([0.5, 0.6, 0.7]).max() <= 1.0
    assert benjamini_hochberg([0.5, 0.6, 0.7]).max() <= 1.0


def test_single_pvalue_is_unchanged():
    assert holm([0.037]) == pytest.approx([0.037])
    assert benjamini_hochberg([0.037]) == pytest.approx([0.037])


def test_family_size_larger_than_the_supplied_vector():
    """The manuscript's family spans more comparisons than one script emits.

    Reproduces the reported marginal claim: the residual-extraction
    interaction has a raw bootstrap p of 0.0096 and sits 11th smallest in a
    family of 15, so its Holm-adjusted p is 0.0096 * (15 - 11 + 1) = 0.0480,
    which clears alpha = 0.05 only just.
    """
    raw = [0.0] * 10 + [0.0096]
    adj = holm(raw, family_size=15)
    assert adj[-1] == pytest.approx(0.0480)
    assert adj[-1] < 0.05


def test_family_size_smaller_than_the_vector_is_rejected():
    with pytest.raises(ValueError, match="smaller than"):
        holm([0.1, 0.2, 0.3], family_size=2)
    with pytest.raises(ValueError, match="smaller than"):
        benjamini_hochberg([0.1, 0.2, 0.3], family_size=2)


def test_bh_is_never_more_conservative_than_holm():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, size=40)
    assert np.all(benjamini_hochberg(p) <= holm(p) + 1e-12)


def test_rejects_out_of_range_and_non_finite_pvalues():
    for bad in ([-0.1, 0.2], [0.2, 1.5], [0.2, np.nan]):
        with pytest.raises(ValueError):
            holm(bad)


def test_empty_input_returns_empty():
    assert holm([]).size == 0
    assert benjamini_hochberg([]).size == 0


def test_adjust_dispatches_by_name_and_rejects_unknown():
    p = [0.01, 0.04]
    assert adjust(p, "holm") == pytest.approx(holm(p))
    assert adjust(p, "benjamini_hochberg") == pytest.approx(benjamini_hochberg(p))
    with pytest.raises(ValueError, match="unknown correction"):
        adjust(p, "sidak")


def test_ties_are_handled_without_reordering_surprises():
    adj = holm([0.02, 0.02, 0.02])
    assert adj == pytest.approx([0.06, 0.06, 0.06])
