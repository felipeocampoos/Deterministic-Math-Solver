from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd
import pytest

import run_medcalc_bench_free_text as harness


def _args(tmp_path: Path, **overrides: object) -> argparse.Namespace:
    values = {
        "dataset": "fixture",
        "split": "test",
        "sample_size": 0,
        "seed": 42,
        "provider": "openai",
        "model": "fixture-model",
        "method": "direct",
        "output_root": str(tmp_path / "output"),
        "retry_attempts": 1,
        "retry_delay": 0.0,
        "api_delay": 0.0,
        "n_batches": 1,
        "batch_size": 0,
        "fresh_checkpoint": False,
        "max_case_words": 250,
        "sampling_mode": "unique",
        "icl_example_id": None,
        "icl_seed": 42,
        "num_candidates": 3,
        "candidate_temperature": 0.7,
        "verifier_risk_threshold": 0.5,
        "max_tokens": 192,
        "selective_gate_risk_policy": "balanced",
        "selective_gate_max_tokens": 96,
        "dataset_revision": None,  # the runner reads it since the dataset revision was pinned
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _rows(count: int = 5) -> list[dict[str, object]]:
    return [
        {
            "id": f"case-{index}",
            "case_text": f"Case {index}",
            "question": "Return the value.",
            "relevant_entities": "",
            "ground_truth_answer": str(index),
            "lower_limit": str(index),
            "upper_limit": str(index),
            "ground_truth_explanation": "",
            "calculator_name": "fixture",
            "category": "fixture",
            "output_type": "integer",
            "note_type": "fixture",
        }
        for index in range(1, count + 1)
    ]


def _patch_main_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    args: argparse.Namespace,
    rows: list[dict[str, object]],
    execute,
) -> None:
    monkeypatch.setattr(harness, "parse_args", lambda: args)
    monkeypatch.setattr(harness, "load_hf_rows", lambda *_args, **_kwargs: rows)
    monkeypatch.setattr(harness, "convert_rows", lambda loaded: loaded)
    monkeypatch.setattr(harness, "maybe_sample", lambda loaded, *_args: loaded)
    monkeypatch.setattr(
        harness,
        "build_default_output_path",
        lambda **_kwargs: tmp_path / "generated.csv",
    )
    monkeypatch.setattr(harness, "save_csv", lambda *_args: None)
    monkeypatch.setattr(harness, "create_client", lambda **_kwargs: object())
    monkeypatch.setattr(harness, "execute_method", execute)
    monkeypatch.setattr(
        harness,
        "create_run_manifest",
        lambda **kwargs: {
            "config": kwargs["config"],
            "extra": kwargs["extra"],
        },
    )
    monkeypatch.setattr(
        harness,
        "save_run_manifest",
        lambda manifest, path: path.write_text(json.dumps(manifest), encoding="utf-8"),
    )


def _success_result(row: dict[str, object]) -> harness.MethodExecutionResult:
    answer = str(row["ground_truth_answer"])
    return harness.MethodExecutionResult(
        raw_prediction=answer,
        parsed_prediction=answer,
        normalized_prediction=answer,
        metadata={},
    )


def test_json_safe_maps_non_finite_floats_to_none():
    """json.dumps's default allow_nan=True emits the bare tokens NaN/Infinity
    for non-finite floats, which is not valid JSON. _json_safe must convert
    them to None so every checkpoint line round-trips through a strict
    JSON parser."""
    payload = {"a": float("nan"), "b": float("inf"), "c": float("-inf"), "d": 1.5}
    safe = harness._json_safe(payload)
    assert safe == {"a": None, "b": None, "c": None, "d": 1.5}
    # Must not raise and must not contain the bare NaN/Infinity tokens.
    encoded = json.dumps(safe)
    assert "NaN" not in encoded and "Infinity" not in encoded
    assert json.loads(encoded) == safe


def test_json_safe_handles_item_raising_typeerror():
    """Some numpy-like objects expose .item() but raise TypeError rather than
    ValueError/AttributeError for unsupported shapes (e.g. a non-scalar
    array). _json_safe must fall back to str() instead of propagating."""

    class _WeirdScalar:
        def item(self):
            raise TypeError("not a scalar")

        def __str__(self):
            return "weird-scalar"

    assert harness._json_safe(_WeirdScalar()) == "weird-scalar"


def test_checkpoint_hash_covers_candidate_and_token_configuration(tmp_path):
    base = _args(tmp_path)
    same_semantics = _args(tmp_path, api_delay=9.0, retry_attempts=8)

    assert harness._checkpoint_config_hash(base, model="m") == (
        harness._checkpoint_config_hash(same_semantics, model="m")
    )
    assert harness._checkpoint_config_hash(base, model="m") != (
        harness._checkpoint_config_hash(_args(tmp_path, max_tokens=4096), model="m")
    )
    assert harness._checkpoint_config_hash(base, model="m") != (
        harness._checkpoint_config_hash(_args(tmp_path, num_candidates=6), model="m")
    )
    assert harness._checkpoint_config_hash(base, model="m") == (
        harness._checkpoint_config_hash(_args(tmp_path, fresh_checkpoint=True), model="m")
    )


def test_load_checkpoint_stops_at_truncated_tail(tmp_path):
    checkpoint = tmp_path / "checkpoint.jsonl"
    checkpoint.write_text(
        json.dumps(
            {
                harness.CHECKPOINT_SLOT_FIELD: "1:1",
                "id": "case-1",
                "_logged_at": "now",
                "_index": 0,
            }
        )
        + "\n"
        + '{"_checkpoint_slot":"1:2","id":',
        encoding="utf-8",
    )

    assert harness._load_checkpoint_rows(checkpoint) == {
        "1:1": {"id": "case-1"}
    }
    with harness.JSONLLogger(checkpoint, append=True) as checkpoint_logger:
        checkpoint_logger.log_dict(
            {
                harness.CHECKPOINT_SLOT_FIELD: "1:2",
                "id": "case-2",
            }
        )
    assert harness._load_checkpoint_rows(checkpoint) == {
        "1:1": {"id": "case-1"},
        "1:2": {"id": "case-2"},
    }


def test_checkpoint_lock_rejects_concurrent_writer_and_recovers(tmp_path):
    lock_path = tmp_path / "checkpoint.lock"
    first = harness._acquire_checkpoint_lock(lock_path, run_id="first")
    with pytest.raises(RuntimeError, match="already owns"):
        harness._acquire_checkpoint_lock(lock_path, run_id="second")
    first.close()

    second = harness._acquire_checkpoint_lock(lock_path, run_id="second")
    second.close()


def test_main_resumes_without_recalls_and_preserves_batch_order(
    monkeypatch,
    tmp_path,
):
    rows = _rows()
    args = _args(tmp_path)
    first_calls: list[str] = []

    def interrupted(**kwargs):
        row_id = str(kwargs["row"]["id"])
        if len(first_calls) == 2:
            raise RuntimeError("simulated preemption")
        first_calls.append(row_id)
        return _success_result(kwargs["row"])

    _patch_main_dependencies(
        monkeypatch,
        tmp_path,
        args=args,
        rows=rows,
        execute=interrupted,
    )
    with pytest.raises(RuntimeError, match="simulated preemption"):
        harness.main()
    assert len(first_calls) == 2

    resumed_calls: list[str] = []

    def resumed(**kwargs):
        resumed_calls.append(str(kwargs["row"]["id"]))
        return _success_result(kwargs["row"])

    monkeypatch.setattr(harness, "execute_method", resumed)
    assert harness.main() == 0
    assert len(resumed_calls) == 3

    output_dir = harness.build_results_dir(
        output_root=args.output_root,
        split=args.split,
        provider=args.provider,
        method=args.method,
        model=args.model,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    with next(output_dir.glob("results_*.csv")).open(newline="", encoding="utf-8") as handle:
        result_rows = list(csv.DictReader(handle))
    expected_order = [
        str(row["id"])
        for _, row in pd.DataFrame(rows)
        .sample(frac=1.0, random_state=args.seed)
        .iterrows()
    ]
    assert [row["id"] for row in result_rows] == expected_order
    assert len({row["id"] for row in result_rows}) == 5
    manifest_path = next(output_dir.glob("run_manifest_*.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["extra"]["resumed_from_checkpoint"] is True
    assert manifest["extra"]["n_rows_loaded_from_checkpoint"] == 2
    assert not list(output_dir.glob("checkpoint_*.jsonl"))


def test_fresh_checkpoint_flag_discards_prior_progress_and_recalls_everything(
    monkeypatch,
    tmp_path,
):
    """--fresh-checkpoint must ignore an existing checkpoint for the same
    seed/config identity and recompute every row, instead of resuming."""
    rows = _rows()
    args = _args(tmp_path)
    first_calls: list[str] = []

    def interrupted(**kwargs):
        row_id = str(kwargs["row"]["id"])
        if len(first_calls) == 2:
            raise RuntimeError("simulated preemption")
        first_calls.append(row_id)
        return _success_result(kwargs["row"])

    _patch_main_dependencies(
        monkeypatch, tmp_path, args=args, rows=rows, execute=interrupted,
    )
    with pytest.raises(RuntimeError, match="simulated preemption"):
        harness.main()
    assert len(first_calls) == 2

    fresh_calls: list[str] = []

    def fresh(**kwargs):
        fresh_calls.append(str(kwargs["row"]["id"]))
        return _success_result(kwargs["row"])

    fresh_args = _args(tmp_path, fresh_checkpoint=True)
    monkeypatch.setattr(harness, "parse_args", lambda: fresh_args)
    monkeypatch.setattr(harness, "execute_method", fresh)
    assert harness.main() == 0
    assert len(fresh_calls) == 5, "every row must be recomputed, none skipped"

    output_dir = harness.build_results_dir(
        output_root=args.output_root,
        split=args.split,
        provider=args.provider,
        method=args.method,
        model=args.model,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    manifest_path = sorted(output_dir.glob("run_manifest_*.json"))[-1]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["extra"]["resumed_from_checkpoint"] is False
    assert manifest["extra"]["n_rows_loaded_from_checkpoint"] == 0


def test_main_preserves_bootstrap_duplicate_slots(monkeypatch, tmp_path):
    rows = _rows(2)
    args = _args(tmp_path, sampling_mode="bootstrap", n_batches=2, batch_size=2)
    calls: list[str] = []

    def execute(**kwargs):
        calls.append(str(kwargs["row"]["id"]))
        return _success_result(kwargs["row"])

    _patch_main_dependencies(
        monkeypatch,
        tmp_path,
        args=args,
        rows=rows,
        execute=execute,
    )
    repeated = pd.DataFrame([rows[0], rows[0]])
    monkeypatch.setattr(
        harness,
        "build_eval_batches",
        lambda **_kwargs: [repeated, repeated],
    )

    assert harness.main() == 0
    assert calls == ["case-1"] * 4
    output_dir = harness.build_results_dir(
        output_root=args.output_root,
        split=args.split,
        provider=args.provider,
        method=args.method,
        model=args.model,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    with next(output_dir.glob("results_*.csv")).open(newline="", encoding="utf-8") as handle:
        result_rows = list(csv.DictReader(handle))
    assert [row["id"] for row in result_rows] == ["case-1"] * 4


def test_main_writes_only_requested_partial_batch(monkeypatch, tmp_path):
    rows = _rows(5)
    args = _args(tmp_path, n_batches=1, batch_size=2)
    _patch_main_dependencies(
        monkeypatch,
        tmp_path,
        args=args,
        rows=rows,
        execute=lambda **kwargs: _success_result(kwargs["row"]),
    )

    assert harness.main() == 0
    output_dir = harness.build_results_dir(
        output_root=args.output_root,
        split=args.split,
        provider=args.provider,
        method=args.method,
        model=args.model,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    with next(output_dir.glob("results_*.csv")).open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 2
