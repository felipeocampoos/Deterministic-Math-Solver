"""Tests for the power table of the supplement (#168): the 'reaches the MDE' flag, the headline rows, and that
the caption's ranges come from the data rather than being typed."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
for p in (MODULE_DIR, MODULE_DIR / "analysis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_supplement_tables as bst  # noqa: E402

COLS = ["family", "solver", "reference", "leaf", "diff_pp", "cluster95", "mde80_cluster", "icc",
        "design_effect", "n_eff", "n_calc"]


def _stats(tmp_path, rows):
    f = tmp_path / "stats.csv"
    pd.DataFrame(rows, columns=COLS).to_csv(f, index=False)
    return str(f)


def _row(fam, solver, diff, mde, icc=0.3, de=6.0, n_eff=150, ci="[-1.00, 9.00]", leaf="all", ref="A3", n_calc=55):
    return [fam, solver, ref, leaf, diff, ci, mde, icc, de, n_eff, n_calc]


def test_reaches_is_absolute_gap_against_mde(tmp_path):
    f = _stats(tmp_path, [_row("qwen", "E4", 3.29, 10.09), _row("qwen", "E1", -43.98, 13.70),
                          _row("qwencoder", "E4", 12.96, 11.28), _row("llama", "E4", -14.56, 14.56)])
    p = bst.power_rows(f).set_index(["family", "solver"])
    assert not p.loc[("qwen", "E4"), "reaches"]
    assert p.loc[("qwen", "E1"), "reaches"]          # negative gaps count by size
    assert p.loc[("qwencoder", "E4"), "reaches"]
    assert p.loc[("llama", "E4"), "reaches"]         # equal to the MDE reaches it


def test_only_the_all_55_leaf_and_the_headline_contrasts_are_used(tmp_path):
    f = _stats(tmp_path, [_row("mistral", "E4", -7.62, 12.95), _row("mistral", "E4", -4.86, 22.63, leaf="covered_all"),
                          _row("mistral", "E4", -3.45, 16.88, ref="A5"), _row("mistral", "E1V", 8.73, 8.47, ref="E1")])
    p = bst.power_rows(f)
    assert list(p.diff_pp) == [-7.62]


def test_caption_ranges_come_from_the_data(tmp_path):
    f = _stats(tmp_path, [_row("qwen", "E4", 3.0, 10.0, icc=0.25, de=5.8, n_eff=190),
                          _row("qwen32b", "E4", 7.0, 10.3, icc=0.43, de=9.1, n_eff=120, ci="[0.47, 14.60]"),
                          _row("qwencoder", "E4", 13.0, 11.3, icc=0.30, de=6.6, n_eff=166),
                          _row("qwen", "E1", -44.0, 13.7)])
    t = bst.s_power(f)
    assert "below the MDE in 2 of 3 checkpoints (reached: Qwen2.5-Coder-7B)" in t
    assert "10.0 to 11.3\\,pp" in t
    assert "ICC of the gap across calculators is 0.25 to 0.43" in t
    assert "120 to 190 effective" in t
    # a gap whose interval excludes 0 but sits below the MDE is called out by name
    assert "can still be below the MDE (Qwen2.5-32B-AWQ)" in t
    assert "tab:s32-power" in t


def test_calcs_needed_scales_the_cluster_mde_to_the_target():
    # K = n_calc (MDE / target)^2, rounded up: 55 (10.09 / 5)^2 = 223.99 -> 224, and an MDE at the target needs the same K
    assert bst.calcs_needed(55, 10.09) == 224
    assert bst.calcs_needed(55, 5.0) == 55
    assert bst.calcs_needed(55, 12.95) == 369
    assert bst.calcs_needed(55, 10.0, target=10.0) == 55


def test_calcs_needed_column_is_only_for_the_program_solve_rows_and_the_caption_gives_its_range(tmp_path):
    f = _stats(tmp_path, [_row("qwen", "E4", 3.29, 10.09), _row("qwen", "E1", -44.0, 13.7),
                          _row("mistral", "E4", -7.62, 12.95)])
    t = bst.s_power(f)
    qwen_prog = [ln for ln in t.splitlines() if ln.startswith("Prog.") and "10.09" in ln][0]
    qwen_blind = [ln for ln in t.splitlines() if ln.startswith("Blind") and "13.70" in ln][0]
    assert qwen_prog.rstrip(" \\").endswith("224") and qwen_blind.rstrip(" \\").endswith("& --")
    assert "---" not in t
    assert "224 to 369 for Program-Solve minus Open-book arithmetic" in t


def test_committed_supplement_contains_the_generated_power_table():
    stats = MODULE_DIR / "output/experiments/paper_paired_stats.csv"
    supp = MODULE_DIR / "output/experiments/supplement_tables.tex"
    if not (stats.exists() and supp.exists()):
        pytest.skip("data files not in this checkout")
    cwd = Path.cwd()
    import os
    os.chdir(MODULE_DIR)
    try:
        want = bst.s_power()
    finally:
        os.chdir(cwd)
    assert want in supp.read_text()
