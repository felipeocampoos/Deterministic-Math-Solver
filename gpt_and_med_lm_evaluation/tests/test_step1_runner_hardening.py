"""Regression tests for Step 1 runner, parser, abstention, and dataset fixes (#261, #263, #267)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_medcalc_bench_free_text as harness  # noqa: E402
from analysis.results_glob import seed_files  # noqa: E402
from prepare_hf_medcalc_bench import build_default_output_path, save_csv  # noqa: E402


def test_extract_numeric_candidates_parses_scientific_notation_and_bare_prose_e():
    assert harness.extract_numeric_candidates("Final answer: 3.822187195e-09") == [
        Decimal("3.822187195E-9")
    ]
    assert harness.extract_numeric_candidates("Final answer: 1.5E+12") == [
        Decimal("1.5E+12")
    ]
    assert harness.extract_numeric_candidates("Stage 3e without digits") == [
        Decimal("3")
    ]
    assert harness.extract_numeric_candidates("Value 3e- without exponent digits") == [
        Decimal("3")
    ]


def test_score_prediction_rejects_scientific_notation_false_positive():
    res = harness.score_prediction(
        raw_prediction="Final answer: 3.822187195e-09",
        output_type="decimal",
        ground_truth_answer="3.82219",
        lower_limit="3.63108",
        upper_limit="4.01330",
    )
    assert res.is_correct is False
    assert res.failure_reason == "outside_tolerance"
    assert Decimal(res.parsed_prediction) == Decimal("3.822187195E-9")

    res_large = harness.score_prediction(
        raw_prediction="Final answer: 1.5E+12",
        output_type="decimal",
        ground_truth_answer="1500000000000",
        lower_limit="1490000000000",
        upper_limit="1510000000000",
    )
    assert res_large.is_correct is True


def test_seed_files_and_truncation_warning_exclude_truthy_abstained_rows(tmp_path):
    rows = [
        {"seed": 42, "raw_prediction": "", "abstained": "True"},
        {"seed": 42, "raw_prediction": "", "abstained": "1"},
        {"seed": 42, "raw_prediction": "", "abstained": "yes"},
        {"seed": 42, "raw_prediction": "42", "abstained": "False"},
    ]
    csv_path = tmp_path / "results_s42.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    assert seed_files(str(tmp_path)) == [str(csv_path)]
    assert (
        harness.warn_if_predictions_look_truncated(
            pd.DataFrame(rows),
            model="Qwen/Qwen2.5-7B-Instruct",
            method="medcalc_tool_extract_solve",
            max_tokens=512,
        )
        is None
    )


def test_warn_if_predictions_look_truncated_logs_program_token_budget():
    df = pd.DataFrame(
        {
            "raw_prediction": ["", "", ""],
            "abstained": [False, False, False],
        }
    )
    msg = harness.warn_if_predictions_look_truncated(
        df,
        model="Qwen/Qwen2.5-7B-Instruct",
        method="medcalc_tool_program_solve",
        max_tokens=192,
        tool_program_max_tokens=2048,
    )
    assert msg is not None
    assert "tool_program_max_tokens=2048" in msg
    assert "--tool-program-max-tokens" in msg


def test_checkpoint_hash_tracks_companion_modules_and_extra_formulas(
    monkeypatch, tmp_path
):
    args = argparse.Namespace(
        dataset="fixture",
        split="test",
        sample_size=0,
        seed=42,
        provider="openai",
        model="m",
        method="direct",
    )
    monkeypatch.delenv("EXTRA_CALCULATOR_FORMULAS_PATH", raising=False)
    base_hash = harness._checkpoint_config_hash(args, model="m")

    extra_file = tmp_path / "extra_formulas.json"
    extra_file.write_text('{"CustomCalc": "a + b"}', encoding="utf-8")
    monkeypatch.setenv("EXTRA_CALCULATOR_FORMULAS_PATH", str(extra_file))
    h1 = harness._checkpoint_config_hash(args, model="m")
    assert h1 != base_hash

    extra_file.write_text('{"CustomCalc": "a * b"}', encoding="utf-8")
    h2 = harness._checkpoint_config_hash(args, model="m")
    assert h2 != h1


def test_generated_csv_path_keys_subset_and_case_ids_and_saves_atomically(tmp_path):
    p_default = build_default_output_path("test", 0, 42)
    p_covered = build_default_output_path("test", 0, 42, calculator_subset="covered")
    ids_a = tmp_path / "testb_ids.csv"
    ids_b = tmp_path / "sub" / "testb_ids.csv"
    ids_b.parent.mkdir()
    ids_a.write_text("id\n1:1\n", encoding="utf-8")
    ids_b.write_text("id\n2:2\n", encoding="utf-8")
    p_ids_a = build_default_output_path("train", 0, 42, case_ids_file=str(ids_a))
    p_ids_b = build_default_output_path("train", 0, 42, case_ids_file=str(ids_b))

    assert p_default == Path("datasets/generated/medcalc_bench/test_all.csv")
    assert p_covered == Path("datasets/generated/medcalc_bench/test_covered_all.csv")
    assert p_ids_a != Path("datasets/generated/medcalc_bench/train_all.csv")
    assert p_ids_a != p_ids_b

    out_csv = tmp_path / "out" / "atomic.csv"
    row = {
        "id": "1:1",
        "case_text": "note",
        "question": "q",
        "relevant_entities": "{}",
        "ground_truth_answer": "5",
        "lower_limit": "5",
        "upper_limit": "5",
        "ground_truth_explanation": "exp",
        "calculator_name": "calc",
        "category": "cat",
        "output_type": "integer",
        "note_type": "note",
    }
    save_csv([row], out_csv)
    assert out_csv.is_file()
    assert not list(out_csv.parent.glob("*.tmp"))
    with out_csv.open(encoding="utf-8") as handle:
        loaded = list(csv.DictReader(handle))
    assert len(loaded) == 1 and loaded[0]["id"] == "1:1"


def test_one_shot_word_cap_zero_max_case_words_respects_positive_one_shot_cap():
    long_note = " ".join(f"w{i}" for i in range(300))
    example = {
        "case_text": " ".join(f"ex{i}" for i in range(60)),
        "question": "Example question?",
        "relevant_entities": "",
        "ground_truth_explanation": "Example reasoning.",
        "ground_truth_answer": "10",
    }

    prompt_zero_120 = harness.build_prompt(
        method="one_shot_cot",
        case_text=long_note,
        question="Real question?",
        output_type="integer",
        relevant_entities="",
        max_case_words=0,
        icl_example=example,
        one_shot_case_words=120,
    )
    assert "ex23" in prompt_zero_120
    assert "ex24" not in prompt_zero_120
    assert "w119" in prompt_zero_120
    assert "w120" not in prompt_zero_120

    prompt_250_120 = harness.build_prompt(
        method="one_shot_cot",
        case_text=long_note,
        question="Real question?",
        output_type="integer",
        relevant_entities="",
        max_case_words=250,
        icl_example=example,
        one_shot_case_words=120,
    )
    assert prompt_zero_120 == prompt_250_120


def test_main_manifest_records_all_arm_defining_flags(monkeypatch, tmp_path):
    args = argparse.Namespace(
        dataset="fixture",
        dataset_revision=None,
        split="test",
        sample_size=0,
        seed=42,
        provider="openai",
        model="fixture-model",
        method="medcalc_tool_program_solve",
        output_root=str(tmp_path / "out"),
        retry_attempts=1,
        retry_delay=0.0,
        api_delay=0.0,
        n_batches=1,
        batch_size=0,
        fresh_checkpoint=False,
        max_case_words=250,
        one_shot_case_words=120,
        sampling_mode="unique",
        icl_example_id=None,
        icl_seed=42,
        num_candidates=3,
        candidate_temperature=0.7,
        verifier_risk_threshold=0.5,
        max_tokens=192,
        tool_extraction_max_tokens=512,
        tool_extraction_max_case_words=0,
        tool_formulate_max_tokens=900,
        tool_program_max_tokens=2048,
        program_python_hint=True,
        program_repair_attempts=2,
        program_votes=5,
        program_open_book=True,
        program_formula_given=False,
        program_entities_given=False,
        unit_aware_extraction=True,
        case_ids_file="",
        calculator_subset="all",
        formulate_repair_attempts=3,
        selective_gate_risk_policy="balanced",
        selective_gate_max_tokens=96,
        entity_mode="gold",
        suppress_formula=False,
        formula_mode="correct",
        formula_mapping_seed=7,
        tool_fallback="llm",
    )
    rows = [
        {
            "id": "1:1",
            "case_text": "Case 1",
            "question": "Q",
            "relevant_entities": "{}",
            "ground_truth_answer": "5",
            "lower_limit": "5",
            "upper_limit": "5",
            "ground_truth_explanation": "E",
            "calculator_name": "Mean Arterial Pressure (MAP)",
            "category": "lab",
            "output_type": "integer",
            "note_type": "note",
        }
    ]
    monkeypatch.setattr(harness, "parse_args", lambda: args)
    monkeypatch.setattr(harness, "load_hf_rows", lambda *_a, **_k: rows)
    monkeypatch.setattr(harness, "convert_rows", lambda loaded: loaded)
    monkeypatch.setattr(harness, "maybe_sample", lambda loaded, *_a: loaded)
    monkeypatch.setattr(
        harness, "build_default_output_path", lambda **_k: tmp_path / "gen.csv"
    )
    monkeypatch.setattr(harness, "save_csv", lambda *_a: None)
    monkeypatch.setattr(harness, "create_client", lambda **_k: object())
    monkeypatch.setattr(
        harness,
        "execute_method",
        lambda **_k: harness.MethodExecutionResult(
            raw_prediction="5",
            parsed_prediction="5",
            normalized_prediction="5",
            metadata={},
        ),
    )
    captured = {}

    def _capture_manifest(**kwargs):
        captured.update(kwargs)
        return {"config": kwargs["config"], "extra": kwargs["extra"]}

    monkeypatch.setattr(harness, "create_run_manifest", _capture_manifest)
    monkeypatch.setattr(
        harness,
        "save_run_manifest",
        lambda m, p: p.write_text(json.dumps(m), encoding="utf-8"),
    )

    assert harness.main() == 0
    cfg = captured["config"]
    assert cfg["program_python_hint"] is True
    assert cfg["program_votes"] == 5
    assert cfg["formulate_repair_attempts"] == 3
    assert cfg["tool_formulate_max_tokens"] == 900
    assert cfg["formula_mode"] == "correct"
    assert cfg["formula_mapping_seed"] == 7
