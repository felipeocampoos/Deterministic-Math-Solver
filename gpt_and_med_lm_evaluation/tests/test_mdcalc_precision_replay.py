"""Unit and regression tests for analysis/mdcalc_precision_replay.py."""
from __future__ import annotations

import hashlib
import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

EVAL_DIR = Path(__file__).resolve().parents[1]
for _path in (str(EVAL_DIR), str(EVAL_DIR / "analysis")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import mdcalc_precision_replay as replay  # noqa: E402
from run_medcalc_bench_free_text import score_prediction  # noqa: E402

EXP_DIR = EVAL_DIR / "output" / "experiments"
OUT_DIR = EXP_DIR / "mdcalc_precision_replay"


@pytest.mark.parametrize(
    ("gt_str", "expected_d"),
    [
        ("42", 0),
        ("-2", 0),
        ("0", 0),
        ("0.0", 1),
        ("90.50", 2),
        ("3.82219", 5),
        ("1,234.50", 2),
        (" 12.340 ", 3),
        ("1.23e-4", 6),
        ("1e-3", 3),
        ("1.2e3", 0),
        ("1.230e+2", 1),
        ("-7.20e-1", 3),
    ],
)
def test_infer_decimal_places(gt_str: str, expected_d: int) -> None:
    assert replay.infer_decimal_places(gt_str) == expected_d


@pytest.mark.parametrize("bad_gt", ["", "   ", "abc", "NaN", "Infinity", "-Infinity"])
def test_infer_decimal_places_rejects_invalid(bad_gt: str) -> None:
    with pytest.raises(ValueError):
        replay.infer_decimal_places(bad_gt)


def test_half_ulp_vs_round_half_up_boundaries() -> None:
    # Positive tie at upper edge: 3.25 rounds half-up to 3.3 != 3.2, while |3.25 - 3.2| <= 0.05.
    assert replay.score_decimal_value(Decimal("3.25"), "3.2", "3.04", "3.36", "published_5pct") is True
    assert replay.score_decimal_value(Decimal("3.25"), "3.2", "3.04", "3.36", "displayed_half_ulp") is True
    assert replay.score_decimal_value(Decimal("3.25"), "3.2", "3.04", "3.36", "displayed_round_half_up") is False

    # Strictly inside the upper tie passes both strict rules; just outside fails both.
    assert replay.score_decimal_value(Decimal("3.249999"), "3.2", "3.04", "3.36", "displayed_half_ulp") is True
    assert replay.score_decimal_value(Decimal("3.249999"), "3.2", "3.04", "3.36", "displayed_round_half_up") is True
    assert replay.score_decimal_value(Decimal("3.250001"), "3.2", "3.04", "3.36", "displayed_half_ulp") is False
    assert replay.score_decimal_value(Decimal("3.250001"), "3.2", "3.04", "3.36", "displayed_round_half_up") is False

    # Positive tie at lower edge: 3.15 rounds half-up away from zero to 3.2.
    assert replay.score_decimal_value(Decimal("3.15"), "3.2", "3.04", "3.36", "displayed_half_ulp") is True
    assert replay.score_decimal_value(Decimal("3.15"), "3.2", "3.04", "3.36", "displayed_round_half_up") is True
    assert replay.score_decimal_value(Decimal("3.149999"), "3.2", "3.04", "3.36", "displayed_half_ulp") is False

    # Negative tie: ROUND_HALF_UP rounds away from zero (-3.25 -> -3.3 != -3.2; -3.15 -> -3.2).
    assert replay.score_decimal_value(Decimal("-3.25"), "-3.2", "-3.36", "-3.04", "displayed_half_ulp") is True
    assert replay.score_decimal_value(Decimal("-3.25"), "-3.2", "-3.36", "-3.04", "displayed_round_half_up") is False
    assert replay.score_decimal_value(Decimal("-3.15"), "-3.2", "-3.36", "-3.04", "displayed_half_ulp") is True
    assert replay.score_decimal_value(Decimal("-3.15"), "-3.2", "-3.36", "-3.04", "displayed_round_half_up") is True

    # Integer-formatted decimal ground truth (d = 0): half-ULP is +/-0.5, wider than +/-5%.
    assert replay.score_decimal_value(Decimal("2.4"), "2", "1.9", "2.1", "published_5pct") is False
    assert replay.score_decimal_value(Decimal("2.4"), "2", "1.9", "2.1", "displayed_half_ulp") is True
    assert replay.score_decimal_value(Decimal("2.4"), "2", "1.9", "2.1", "displayed_round_half_up") is True
    assert replay.score_decimal_value(Decimal("2.5"), "2", "1.9", "2.1", "displayed_half_ulp") is True
    assert replay.score_decimal_value(Decimal("2.5"), "2", "1.9", "2.1", "displayed_round_half_up") is False

    # Scientific notation ground truth (d = 6 for 1.23e-4).
    assert replay.score_decimal_value(Decimal("0.0001234"), "1.23e-4", "0.000117", "0.000129", "displayed_half_ulp") is True
    assert replay.score_decimal_value(Decimal("0.0001234"), "1.23e-4", "0.000117", "0.000129", "displayed_round_half_up") is True
    assert replay.score_decimal_value(Decimal("0.000124"), "1.23e-4", "0.000117", "0.000129", "displayed_half_ulp") is False

    # Overflowing or non-finite predictions fail cleanly without raising.
    for bad_pred in (None, Decimal("NaN"), Decimal("Infinity"), Decimal("1e50")):
        for rule in replay.RULES:
            assert replay.score_decimal_value(bad_pred, "3.2", "3.04", "3.36", rule) is False


def test_own_precision_rule() -> None:
    # Prediction has fewer decimals than 5-decimal gold: rounded to prediction's precision (1 or 0 decimals).
    assert replay.score_decimal_value(Decimal("22.7"), "22.68431", "21.55", "23.82", "displayed_half_ulp") is False
    assert replay.score_decimal_value(Decimal("22.7"), "22.68431", "21.55", "23.82", "own_precision") is True
    assert replay.score_decimal_value(Decimal("22.6"), "22.68431", "21.55", "23.82", "own_precision") is False
    assert replay.score_decimal_value(Decimal("354"), "354.44444", "336.72", "372.17", "own_precision") is True
    assert replay.score_decimal_value(Decimal("355"), "354.44444", "336.72", "372.17", "own_precision") is False

    # Prediction has more decimals than gold (e.g. full Python float vs 1-decimal gold): min(d_pred, d_gt) = d_gt.
    assert replay.score_decimal_value(Decimal("22.749999"), "22.7", "21.57", "23.84", "own_precision") is True
    assert replay.score_decimal_value(Decimal("22.750000"), "22.7", "21.57", "23.84", "own_precision") is False


def test_non_decimal_rows_match_score_prediction() -> None:
    cases = [
        ("integer", "Final answer: 10.0", "10.0", "10", "10", "10"),
        ("integer", "Final answer: 10.1", "10.1", "10", "10", "10"),
        ("date", "Final answer: 2003-04-25", "2003-04-25", "04/25/2003", "", ""),
        ("date", "Final answer: (14 weeks, 1 day)", "14w1d", "('14 weeks', '1 days')", "", ""),
        ("date", "Final answer: 2003-04-26", "2003-04-26", "04/25/2003", "", ""),
        ("tuple", "Final answer: (1,  2)", "(1,  2)", "(1, 2)", "", ""),
        ("tuple", "Final answer: (1, 3)", "(1, 3)", "(1, 2)", "", ""),
    ]
    for otype, raw, parsed, gt, lo, hi in cases:
        expected = bool(
            score_prediction(
                raw_prediction=raw,
                output_type=otype,
                ground_truth_answer=gt,
                lower_limit=lo,
                upper_limit=hi,
            ).is_correct
        )
        for rule in replay.RULES:
            got = replay.score_row(
                raw_prediction=raw,
                parsed_prediction=parsed,
                output_type=otype,
                ground_truth_answer=gt,
                lower_limit=lo,
                upper_limit=hi,
                rule=rule,
            )
            assert got is expected


def test_published_5pct_and_format_flips_match_committed_stats() -> None:
    gaps = pd.read_csv(OUT_DIR / "precision_gaps.csv")
    paper = pd.read_csv(EXP_DIR / "paper_paired_stats.csv")
    gptoss = pd.read_csv(EXP_DIR / "gptoss_programsolve" / "e4_p8192_gaps.csv")

    p5 = gaps[gaps["rule"] == "published_5pct"].set_index("family")
    ulp = gaps[gaps["rule"] == "displayed_half_ulp"].set_index("family")
    own = gaps[gaps["rule"] == "own_precision"].set_index("family")
    open_weight_families = [
        "qwen",
        "qwen32b",
        "qwencoder",
        "qwen72b",
        "mistral",
        "phi35",
        "llama",
        "medgemma4b",
        "medgemma27b",
    ]
    for fam in open_weight_families:
        ref_row = paper[(paper["family"] == fam) & (paper["solver"] == "E4") & (paper["reference"] == "A3") & (paper["leaf"] == "all")]
        assert len(ref_row) == 1
        ref = ref_row.iloc[0]
        got = p5.loc[fam]
        assert got["e4_acc"] == pytest.approx(ref["solver_acc"], abs=0.0)
        assert got["a3_acc"] == pytest.approx(ref["ref_acc"], abs=0.0)
        assert got["diff_pp"] == pytest.approx(ref["diff_pp"], abs=0.0)
        assert got["cluster95"] == ref["cluster95"]
        assert got["case95"] == ref["case95"]
        assert int(got["wins"]) == int(ref["wins"])
        assert int(got["losses"]) == int(ref["losses"])
        assert got["cluster_perm_p"] == pytest.approx(ref["cluster_perm_p"], abs=0.0)

    # Verify primary gptoss comparator (E4@8192 vs A3full) and #259 same-stack rerun (E4@8192 vs A3full_rule).
    for fam, contrast in (("gptoss", "E4_p8192 - A3full"), ("gptoss_samestack", "E4_p8192 - A3full_rule")):
        ref_row = gptoss[gptoss["contrast"] == contrast]
        assert len(ref_row) == 1
        ref = ref_row.iloc[0]
        got = p5.loc[fam]
        assert got["e4_acc"] == pytest.approx(ref["solver_acc_pp"], abs=0.0)
        assert got["a3_acc"] == pytest.approx(ref["ref_acc_pp"], abs=0.0)
        assert got["diff_pp"] == pytest.approx(ref["diff_pp"], abs=0.0)
        assert got["cluster95"] == ref["cluster95_pp"]
        assert got["case95"] == ref["case95_pp"]

    # Verify independently audited format-flip shares and decimal own_precision gaps.
    expected_flips = {
        "qwen": (1758, 96.2, 800, 28.4, 10.74),
        "qwen32b": (1844, 94.3, 745, 27.5, 12.68),
        "qwencoder": (1715, 96.7, 761, 48.4, 25.03),
        "mistral": (939, 87.0, 377, 56.0, 9.12),
        "phi35": (1469, 85.8, 585, 28.9, 21.53),
    }
    for fam, (a3_flips, a3_pct, e4_flips, e4_pct, dec_own_diff) in expected_flips.items():
        assert int(ulp.loc[fam, "a3_5pct_to_ulp_flips"]) == a3_flips
        assert float(ulp.loc[fam, "a3_flips_fewer_decimals_pct"]) == pytest.approx(a3_pct, abs=0.05)
        assert int(ulp.loc[fam, "e4_5pct_to_ulp_flips"]) == e4_flips
        assert float(ulp.loc[fam, "e4_flips_fewer_decimals_pct"]) == pytest.approx(e4_pct, abs=0.05)
        assert float(own.loc[fam, "decimal_diff_pp"]) == pytest.approx(dec_own_diff, abs=0.01)

    # Verify per-calculator table reconciles with precision_gaps.csv and metadata counts.
    calcs = pd.read_csv(OUT_DIR / "per_calculator_deltas.csv")
    assert len(gaps) == 11 * 4
    assert len(calcs) == 11 * 55
    assert (gaps["n_calc"] == 55).all()
    assert (gaps["n_cases"] == 1100).all()
    assert (gaps["n_seeds"] == 5).all()
    assert (gaps["n_case_seed"] == 5500).all()
    for fam in p5.index:
        sub = calcs[calcs["family"] == fam]
        assert round(float(sub["a3_5pct"].mean()), 2) == pytest.approx(float(p5.loc[fam, "a3_acc"]), abs=0.01)
        assert round(float(sub["e4_5pct"].mean()), 2) == pytest.approx(float(p5.loc[fam, "e4_acc"]), abs=0.01)
        assert round(float(sub["a3_own_precision"].mean()), 2) == pytest.approx(float(own.loc[fam, "a3_acc"]), abs=0.01)
        assert round(float(sub["e4_own_precision"].mean()), 2) == pytest.approx(float(own.loc[fam, "e4_acc"]), abs=0.01)

    md = (OUT_DIR / "RESULTS.md").read_text(encoding="utf-8")
    assert "\u2014" not in md and "\u2013" not in md and (" " + "-" * 2 + " ") not in md
    assert "own_precision" in md
    assert "intermediate rounding" in md


def _write_synthetic_ladder(exp_root: Path, fam: str) -> None:
    case_specs = [
        ("c1:1", "Calc A", "decimal", "90.0", "85.5", "94.5", "90.02", "93.0"),
        ("c1:2", "Calc A", "decimal", "3.2", "3.04", "3.36", "3.21", "3.25"),
        ("c2:1", "Calc B", "decimal", "10.0", "9.5", "10.5", "10.02", "10.50"),
        ("c2:2", "Calc B", "decimal", "5.0", "4.75", "5.25", "4.0", "5.0"),
        ("c3:1", "Calc C", "integer", "5", "5", "5", "5", "5"),
        ("c3:2", "Calc C", "integer", "8", "8", "8", "8", "7"),
        ("c4:1", "Calc D", "date", "04/25/2003", "", "", "04/25/2003", "04/25/2003"),
        ("c4:2", "Calc D", "date", "05/01/2003", "", "", "05/01/2003", "05/02/2003"),
    ]
    arm_meta = {
        "E4": ("medcalc_tool_program_solve", True, "gold", True),
        "A3": ("medcalc_open_book", False, "gold", True),
    }
    for arm, (method, prog_ob, emode, fpres) in arm_meta.items():
        leaf_dir = exp_root / f"medcalc_bench_decomp_ladder_{fam}" / arm / "test" / "p" / "free_text" / method / "m" / "all"
        leaf_dir.mkdir(parents=True, exist_ok=True)
        for seed in (42, 43):
            rows = []
            for cid, calc, otype, gt, lo, hi, e4_pred, a3_pred in case_specs:
                pred = e4_pred if arm == "E4" else a3_pred
                rows.append(
                    dict(
                        id=cid,
                        seed=seed,
                        calculator_name=calc,
                        output_type=otype,
                        ground_truth_answer=gt,
                        lower_limit=lo,
                        upper_limit=hi,
                        raw_prediction=f"Final answer: {pred}",
                        parsed_prediction=pred if otype != "date" else pred,
                        is_correct=True,
                        run_id=f"r_{arm}_{seed}",
                        entity_mode=emode,
                        program_open_book=prog_ob,
                        open_book=(arm == "A3"),
                        formula_present=fpres,
                        suppress_formula=False,
                    )
                )
            pd.DataFrame(rows).to_csv(leaf_dir / f"results_20260101_000000_s{seed}.csv", index=False)


def _tree_digests(root: Path) -> dict[str, str]:
    return {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*.csv"))}


def test_byte_identical_reproducibility_and_input_immutability(tmp_path: Path) -> None:
    exp_root = tmp_path / "exp"
    _write_synthetic_ladder(exp_root, "qwen")
    before = _tree_digests(exp_root)

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    assert replay.main([str(out_a), "--experiments-root", str(exp_root), "--families", "qwen", "--draws", "200", "--seed", "0"]) == 0
    assert replay.main([str(out_b), "--experiments-root", str(exp_root), "--families", "qwen", "--draws", "200", "--seed", "0"]) == 0
    assert _tree_digests(exp_root) == before

    for fname in ("precision_gaps.csv", "per_calculator_deltas.csv", "RESULTS.md"):
        assert (out_a / fname).read_bytes() == (out_b / fname).read_bytes()

    gaps = pd.read_csv(out_a / "precision_gaps.csv").set_index("rule")
    assert gaps.loc["published_5pct", "a3_acc"] == pytest.approx(75.0)
    assert gaps.loc["published_5pct", "e4_acc"] == pytest.approx(87.5)
    assert gaps.loc["published_5pct", "diff_pp"] == pytest.approx(12.5)
    assert gaps.loc["displayed_half_ulp", "a3_acc"] == pytest.approx(50.0)
    assert gaps.loc["displayed_half_ulp", "e4_acc"] == pytest.approx(87.5)
    assert gaps.loc["displayed_half_ulp", "diff_pp"] == pytest.approx(37.5)
    assert gaps.loc["displayed_round_half_up", "a3_acc"] == pytest.approx(37.5)
    assert gaps.loc["displayed_round_half_up", "e4_acc"] == pytest.approx(87.5)
    assert gaps.loc["displayed_round_half_up", "diff_pp"] == pytest.approx(50.0)
    assert gaps.loc["own_precision", "a3_acc"] == pytest.approx(37.5)
    assert gaps.loc["own_precision", "e4_acc"] == pytest.approx(87.5)
    assert gaps.loc["own_precision", "diff_pp"] == pytest.approx(50.0)
