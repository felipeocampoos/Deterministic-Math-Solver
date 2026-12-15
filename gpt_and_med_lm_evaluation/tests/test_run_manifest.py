"""Tests for run manifest comparability checks."""

from __future__ import annotations

import importlib.metadata
import io
import json
import urllib.error

from refinement.run_manifest import compare_run_manifests, create_run_manifest


def _manifest(*, commit_sha: str = "abc123", overrides: dict | None = None) -> dict:
    manifest = {
        "provider": "openai",
        "model": "gpt-4o",
        "dataset": {
            "input_path": "datasets/CUPCASE_RTEST_eval_20.csv",
            "dataset_preset": "custom",
        },
        "config": {
            "max_iterations": 3,
            "clinical_threshold": 3,
            "similarity_threshold": 0.65,
            "disclosure_fraction": 0.2,
            "early_confidence_threshold": 0.8,
            "revision_instability_threshold": 0.5,
            "curiosity_threshold": 0,
            "humility_threshold": 0,
            "random_seed": 42,
            "sampling_mode": "unique",
            "n_batches": 1,
            "batch_size": 20,
        },
        "git": {
            "commit_sha": commit_sha,
        },
    }
    if overrides:
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(manifest.get(key), dict):
                manifest[key] = {**manifest[key], **value}
            else:
                manifest[key] = value
    return manifest


def test_compare_run_manifests_rejects_different_git_commits():
    baseline = _manifest(commit_sha="abc123")
    refined = _manifest(commit_sha="def456")

    result = compare_run_manifests(baseline, refined)

    assert result["is_comparable"] is False
    assert any(mismatch["field"] == "git.commit_sha" for mismatch in result["mismatches"])


def test_compare_run_manifests_rejects_refinement_knob_mismatches():
    baseline = _manifest()
    refined = _manifest(
        overrides={
            "config": {
                "max_iterations": 5,
                "clinical_threshold": 4,
                "similarity_threshold": 0.7,
            }
        }
    )

    result = compare_run_manifests(baseline, refined)

    assert result["is_comparable"] is False
    mismatch_fields = {mismatch["field"] for mismatch in result["mismatches"]}
    assert "config.max_iterations" in mismatch_fields
    assert "config.clinical_threshold" in mismatch_fields
    assert "config.similarity_threshold" in mismatch_fields


def test_compare_run_manifests_rejects_both_sides_null_commit_sha():
    # #77: a git probe that failed on both runs (e.g. a `safe.directory`
    # refusal) recorded commit_sha=None on both sides, and None == None
    # was reported as a match -- certifying two runs of unknown provenance
    # as code-identical.
    baseline = _manifest(commit_sha=None)
    refined = _manifest(commit_sha=None)

    result = compare_run_manifests(baseline, refined)

    assert result["is_comparable"] is False
    assert any(mismatch["field"] == "git.commit_sha" for mismatch in result["mismatches"])


def test_compare_run_manifests_still_matches_equal_non_null_values():
    baseline = _manifest(commit_sha="abc123")
    refined = _manifest(commit_sha="abc123")

    result = compare_run_manifests(baseline, refined)

    assert result["is_comparable"] is True
    assert "git commit" in result["matches"]


def test_compare_run_manifests_does_not_flag_optional_knobs_absent_on_both_sides():
    # #79 follow-up on #77: the "both sides unresolved" rule must only fire
    # for a field that was probed and recorded null, not for an optional
    # refinement knob that a plain free-text manifest never writes at all.
    # Two ordinary free-text manifests (no `config.max_iterations` etc. key
    # present, rather than present-with-None) must still compare equal.
    def _free_text_manifest(*, commit_sha: str) -> dict:
        return {
            "provider": "openai",
            "model": "gpt-4.1-nano",
            "dataset": {
                "input_path": "datasets/generated/medcalc_bench/test_all.csv",
                "dataset_preset": "custom",
            },
            "config": {
                "random_seed": 43,
                "sampling_mode": "unique",
                "n_batches": 1,
                "batch_size": 1100,
            },
            "git": {"commit_sha": commit_sha},
        }

    baseline = _free_text_manifest(commit_sha="abc123")
    refined = _free_text_manifest(commit_sha="abc123")

    result = compare_run_manifests(baseline, refined)

    assert result["is_comparable"] is True
    assert not any(
        m["field"] == "config.max_iterations" for m in result["mismatches"]
    )


# --- environment/serving provenance (#22) ---

def _build_manifest(*, provider="openai", model="gpt-4.1-nano", dataset=None):
    return create_run_manifest(
        script_path=__file__,
        output_paths={},
        config={},
        dataset=dataset or {},
        task="free_text",
        provider=provider,
        model=model,
    )


def test_config_block_round_trips_program_open_book(monkeypatch):
    # The manifest must carry program_open_book (and the formula/entities-given
    # flags): without it, a Program-Solve run's directory cannot be told apart
    # from a variable-blind one (issue #163).
    manifest = create_run_manifest(
        script_path=__file__,
        output_paths={},
        config={
            "method": "medcalc_tool_program_solve",
            "entity_mode": "gold",
            "program_open_book": True,
            "program_formula_given": True,
            "program_entities_given": True,
        },
        dataset={},
        task="free_text",
        provider="openai_compatible",
        model="Qwen/Qwen2.5-7B-Instruct",
    )
    assert manifest["config"]["program_open_book"] is True
    assert manifest["config"]["program_formula_given"] is True
    assert manifest["config"]["program_entities_given"] is True
    assert manifest["config"]["entity_mode"] == "gold"


def test_environment_reports_none_for_a_package_not_installed_in_this_venv(monkeypatch):
    # vllm specifically lives in a separate venv from the eval client -- this
    # must resolve to None, never raise, and never import vllm to find out.
    monkeypatch.delenv("OPENAI_COMPATIBLE_VLLM_VERSION", raising=False)
    real_version = importlib.metadata.version

    def fake_version(name):
        if name == "vllm":
            raise importlib.metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    manifest = _build_manifest()
    assert manifest["environment"]["vllm_version"] is None


def test_environment_vllm_version_pulled_from_env_when_present(monkeypatch):
    # The slurm launcher publishes the server's own vllm version (a different
    # venv from the eval client) via this env var, same pattern as
    # OPENAI_COMPATIBLE_MODEL_REVISION below (#22).
    monkeypatch.setenv("OPENAI_COMPATIBLE_VLLM_VERSION", "0.26.0")
    manifest = _build_manifest()
    assert manifest["environment"]["vllm_version"] == "0.26.0"


def test_environment_reports_installed_package_versions():
    manifest = _build_manifest()
    # torch/transformers/openai are installed in the eval venv today.
    assert manifest["environment"]["torch_version"] is not None
    assert manifest["environment"]["openai_client_version"] is not None
    assert manifest["environment"]["hostname"]


def test_serving_block_is_none_for_non_openai_compatible_provider():
    manifest = _build_manifest(provider="openai")
    assert manifest["serving"] is None


def test_serving_block_reports_base_url_and_served_model_arg(monkeypatch):
    monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)
    manifest = _build_manifest(
        provider="openai_compatible", model="Qwen/Qwen2.5-7B-Instruct"
    )
    assert manifest["serving"]["base_url"] is None
    assert manifest["serving"]["served_model_arg"] == "Qwen/Qwen2.5-7B-Instruct"
    assert manifest["serving"]["models_self_report"] is None


def test_serving_block_parses_the_models_self_report_on_success(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://fake-vllm-host:8000/v1")

    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    payload = json.dumps(
        {"data": [{"id": "Qwen/Qwen2.5-7B-Instruct", "created": 1735689600}]}
    ).encode("utf-8")

    def fake_urlopen(request, timeout=None):
        assert request.full_url == "http://fake-vllm-host:8000/v1/models"
        return FakeResponse(payload)

    monkeypatch.setattr("refinement.run_manifest.urllib.request.urlopen", fake_urlopen)
    manifest = _build_manifest(provider="openai_compatible", model="Qwen/Qwen2.5-7B-Instruct")

    assert manifest["serving"]["models_self_report"] == {
        "id": "Qwen/Qwen2.5-7B-Instruct",
        "created": 1735689600,
    }


def test_serving_block_never_raises_when_the_server_is_unreachable(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://unreachable-host:8000/v1")

    def fake_urlopen(request, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("refinement.run_manifest.urllib.request.urlopen", fake_urlopen)
    manifest = _build_manifest(provider="openai_compatible", model="Qwen/Qwen2.5-7B-Instruct")

    assert manifest["serving"]["base_url"] == "http://unreachable-host:8000/v1"
    assert manifest["serving"]["models_self_report"] is None


def test_checkpoint_revision_pulled_from_env_for_openai_compatible(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_MODEL_REVISION", "a" * 40)
    manifest = _build_manifest(provider="openai_compatible", model="Qwen/Qwen2.5-7B-Instruct")
    assert manifest["dataset"]["checkpoint_revision"] == "a" * 40


def test_checkpoint_revision_absent_for_non_openai_compatible_provider(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_MODEL_REVISION", "a" * 40)
    manifest = _build_manifest(provider="openai", model="gpt-4.1-nano")
    assert "checkpoint_revision" not in manifest["dataset"]


def test_checkpoint_revision_does_not_override_an_explicit_dataset_value(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_MODEL_REVISION", "a" * 40)
    manifest = _build_manifest(
        provider="openai_compatible",
        model="Qwen/Qwen2.5-7B-Instruct",
        dataset={"checkpoint_revision": "b" * 40},
    )
    assert manifest["dataset"]["checkpoint_revision"] == "b" * 40
