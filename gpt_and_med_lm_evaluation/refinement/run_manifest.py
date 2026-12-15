"""Run manifest utilities for experiment provenance and comparison."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union


def _repo_root_from(script_path: Union[str, Path]) -> Path:
    script_path = Path(script_path).resolve()
    for candidate in [script_path.parent, *script_path.parents]:
        if (candidate / ".git").exists():
            return candidate
    return script_path.parents[1]


def _safe_git_output(repo_root: Path, args: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """Returns (output, probe_error). probe_error is None on success, else a
    short description of why the probe failed (e.g. a `safe.directory`
    refusal), so a manifest can record *why* a field is null instead of
    just recording null."""
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        return None, (exc.stderr or str(exc)).strip()
    except FileNotFoundError as exc:
        return None, str(exc)
    return completed.stdout.strip(), None


def get_git_context(repo_root: Union[str, Path]) -> Dict[str, Any]:
    repo_root = Path(repo_root)
    commit, commit_err = _safe_git_output(repo_root, ["rev-parse", "HEAD"])
    branch, branch_err = _safe_git_output(repo_root, ["branch", "--show-current"])
    status, status_err = _safe_git_output(repo_root, ["status", "--porcelain"])
    probe_error = commit_err or branch_err or status_err
    context: Dict[str, Any] = {
        "repo_root": str(repo_root),
        "commit_sha": commit,
        "branch": branch,
        "dirty_worktree": bool(status) if status is not None else None,
    }
    if probe_error is not None:
        context["probe_error"] = probe_error
    return context


def _probe_package_version(package: str) -> Optional[str]:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _probe_gpu_info() -> Dict[str, Any]:
    """Best-effort GPU details. `driver_version` comes from `nvidia-smi`
    rather than torch, which has no stable public API for it."""
    info: Dict[str, Any] = {
        "cuda_runtime": None,
        "driver_version": None,
        "gpu_names": None,
    }
    try:
        import torch

        info["cuda_runtime"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu_names"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
    except Exception:
        pass
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            info["driver_version"] = completed.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return info


def _probe_environment() -> Dict[str, Any]:
    """Environment provenance, best effort. Package versions come from
    `importlib.metadata` rather than importing the packages themselves --
    critical for `vllm`, which lives in a separate venv (`.venv-vllm`) from
    the eval client (`.venv312`); importing it here would record the wrong
    thing or nothing. `importlib.metadata.version` just reads installed-
    package metadata without executing the package, so it correctly reports
    None for vllm without ever importing it (see #22). The slurm launcher
    can publish the server's own vllm version via OPENAI_COMPATIBLE_VLLM_VERSION
    (mirroring OPENAI_COMPATIBLE_MODEL_REVISION below), which wins when set,
    since the client-side probe can never see the server's venv."""
    env: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": None,
        "vllm_version": os.environ.get("OPENAI_COMPATIBLE_VLLM_VERSION") or _probe_package_version("vllm"),
        "torch_version": _probe_package_version("torch"),
        "transformers_version": _probe_package_version("transformers"),
        "openai_client_version": _probe_package_version("openai"),
    }
    try:
        env["hostname"] = socket.gethostname()
    except Exception:
        pass
    env.update(_probe_gpu_info())
    return env


def _probe_serving(provider: str, model: str) -> Optional[Dict[str, Any]]:
    """Record of the process actually holding the weights, for
    provider="openai_compatible" (vLLM/llama.cpp-style servers) runs. Never
    raises -- a failed probe just means null fields, not a crashed run.

    The server's own `/models` self-report is the only field here that
    comes from the process that actually answered, so it's the load-bearing
    one (see #22): the client venv can only ever report what it has
    installed, not what served the request.
    """
    if provider != "openai_compatible":
        return None
    base_url = os.environ.get("OPENAI_COMPATIBLE_BASE_URL")
    serving: Dict[str, Any] = {
        "base_url": base_url,
        "served_model_arg": model,
        "models_self_report": None,
    }
    if not base_url:
        return serving
    try:
        request = urllib.request.Request(base_url.rstrip("/") + "/models")
        with urllib.request.urlopen(request, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        data = payload.get("data") or []
        if data:
            serving["models_self_report"] = {
                "id": data[0].get("id"),
                "created": data[0].get("created"),
            }
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
        pass
    return serving


def create_run_manifest(
    *,
    script_path: Union[str, Path],
    output_paths: Mapping[str, Union[str, Path, None]],
    config: Mapping[str, Any],
    dataset: Mapping[str, Any],
    task: str,
    provider: str,
    model: str,
    variant: Optional[str] = None,
    runtime_seconds: Optional[float] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    script_path = Path(script_path).resolve()
    repo_root = _repo_root_from(script_path)
    dataset_dict = dict(dataset)
    if provider == "openai_compatible" and "checkpoint_revision" not in dataset_dict:
        # Set by the vLLM launcher (see slurm/vllm_server_*.slurm), not
        # resolved here: the eval process may not have network access on
        # the compute node it runs on (#22).
        dataset_dict["checkpoint_revision"] = os.environ.get(
            "OPENAI_COMPATIBLE_MODEL_REVISION"
        )
    manifest = {
        "timestamp": datetime.now().isoformat(),
        "script_name": script_path.name,
        "script_path": str(script_path),
        "task": task,
        "provider": provider,
        "model": model,
        "variant": variant,
        "runtime_seconds": runtime_seconds,
        "dataset": dataset_dict,
        "config": dict(config),
        "output_paths": {
            key: (str(value) if value is not None else None)
            for key, value in output_paths.items()
        },
        "environment": _probe_environment(),
        "serving": _probe_serving(provider, model),
        "git": get_git_context(repo_root),
    }
    if extra:
        manifest["extra"] = dict(extra)
    return manifest


def save_run_manifest(
    manifest: Mapping[str, Any],
    output_path: Union[str, Path],
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)


def load_run_manifest(path: Union[str, Path]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def compare_run_manifests(
    baseline_manifest: Mapping[str, Any],
    refined_manifest: Mapping[str, Any],
    *,
    fields: Iterable[Tuple[str, str]] = (
        ("git.commit_sha", "git commit"),
        ("provider", "provider"),
        ("model", "model"),
        ("dataset.input_path", "dataset input_path"),
        ("dataset.dataset_preset", "dataset preset"),
        ("config.max_iterations", "max_iterations"),
        ("config.clinical_threshold", "clinical_threshold"),
        ("config.similarity_threshold", "similarity_threshold"),
        ("config.disclosure_fraction", "disclosure_fraction"),
        ("config.early_confidence_threshold", "early_confidence_threshold"),
        ("config.revision_instability_threshold", "revision_instability_threshold"),
        ("config.curiosity_threshold", "curiosity_threshold"),
        ("config.humility_threshold", "humility_threshold"),
        ("config.random_seed", "random seed"),
        ("config.sampling_mode", "sampling mode"),
        ("config.n_batches", "n_batches"),
        ("config.batch_size", "batch_size"),
    ),
) -> Dict[str, Any]:
    mismatches: List[Dict[str, Any]] = []
    matches: List[str] = []
    _ABSENT = object()  # distinguishes "key not in manifest" from "key present, value None"

    def resolve(data: Mapping[str, Any], dotted_key: str) -> Any:
        current: Any = data
        for key in dotted_key.split("."):
            if not isinstance(current, Mapping) or key not in current:
                return _ABSENT
            current = current[key]
        return current

    for dotted_key, label in fields:
        baseline_value = resolve(baseline_manifest, dotted_key)
        refined_value = resolve(refined_manifest, dotted_key)
        baseline_absent = baseline_value is _ABSENT
        refined_absent = refined_value is _ABSENT

        # Neither manifest has this optional field at all (e.g. a refinement
        # knob a plain free-text run never writes) -- nothing to compare, and
        # not a mismatch: absent-on-both is not the same claim as
        # present-with-null-on-both.
        if baseline_absent and refined_absent:
            continue

        # A field that ran its probe on both sides and recorded null (e.g. a
        # git probe that errored) is unknown on both sides, not equal --
        # treating None == None as a match let two runs with no recorded
        # commit_sha certify as code-identical.
        if (
            not baseline_absent
            and not refined_absent
            and baseline_value is None
            and refined_value is None
        ):
            mismatches.append(
                {
                    "field": dotted_key,
                    "label": label,
                    "baseline": baseline_value,
                    "refined": refined_value,
                    "reason": "both sides unresolved",
                }
            )
            continue

        resolved_baseline = None if baseline_absent else baseline_value
        resolved_refined = None if refined_absent else refined_value
        if resolved_baseline == resolved_refined:
            matches.append(label)
            continue
        mismatches.append(
            {
                "field": dotted_key,
                "label": label,
                "baseline": resolved_baseline,
                "refined": resolved_refined,
            }
        )

    return {
        "is_comparable": len(mismatches) == 0,
        "matches": matches,
        "mismatches": mismatches,
    }
