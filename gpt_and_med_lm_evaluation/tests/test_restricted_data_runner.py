"""The MedCalc runner refuses to send MIMIC-derived data to a hosted API, before it loads, writes or calls anything
(decision of 15 Nov 2026, task/MIMIC_DATA_POLICY.md)."""
from __future__ import annotations

import json
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import run_medcalc_bench_free_text as harness
from tests.test_checkpoint_resume import _args, _patch_main_dependencies, _rows, _success_result


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any attempt to open a non-loopback connection fails the test, so a leak cannot pass silently."""
    real_connect = socket.socket.connect

    def guarded(self, address, *a, **k):
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"network call to {address}")
        return real_connect(self, address, *a, **k)

    tracked = ("BODHI_RESTRICTED_DATA", "OPENAI_API_KEY", "OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_MODEL")
    before = {key: os.environ.get(key) for key in tracked}
    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.delenv("BODHI_RESTRICTED_DATA", raising=False)
    yield
    for key, value in before.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _run(monkeypatch, tmp_path, calls, **overrides):
    args = _args(tmp_path, **overrides)

    def execute(**kw):
        calls.append("execute")
        return _success_result(kw["row"])

    _patch_main_dependencies(monkeypatch, tmp_path, args=args, rows=_rows(2), execute=execute)
    loads = []
    monkeypatch.setattr(harness, "load_hf_rows", lambda *a, **k: loads.append(1) or _rows(2))
    clients = []
    monkeypatch.setattr(harness, "create_client", lambda **k: clients.append(k) or object())
    harness.main()
    return loads, clients


@pytest.mark.parametrize("provider", ["openai", "deepseek"])
def test_hosted_provider_with_mimic_dataset_stops_before_anything_happens(monkeypatch, tmp_path, provider):
    loads, clients, calls = [], [], []
    args = _args(tmp_path, provider=provider, dataset="datasets/mimic_calc_v2")
    _patch_main_dependencies(monkeypatch, tmp_path, args=args, rows=_rows(2), execute=lambda **k: calls.append(1))
    monkeypatch.setattr(harness, "load_hf_rows", lambda *a, **k: loads.append(1))
    monkeypatch.setattr(harness, "create_client", lambda **k: clients.append(k))
    with pytest.raises(RuntimeError, match="Restricted data"):
        harness.main()
    assert loads == [] and clients == [] and calls == []
    assert not (tmp_path / "output").exists()


def test_openai_compatible_to_the_openai_api_is_refused_for_mimic(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://api.openai.com/v1")
    with pytest.raises(RuntimeError, match="Restricted data"):
        _run(monkeypatch, tmp_path, [], provider="openai_compatible", dataset="datasets/MIMIC_calc")


def test_local_endpoint_runs_for_mimic(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:8000/v1")
    calls = []
    loads, clients = _run(monkeypatch, tmp_path, calls, provider="openai_compatible", dataset="datasets/mimic_calc")
    assert loads == [1] and clients[0]["restricted_data"] is True and calls


def test_public_dataset_with_hosted_api_is_unaffected(monkeypatch, tmp_path):
    calls = []
    loads, clients = _run(monkeypatch, tmp_path, calls, provider="openai", dataset="ncbi/MedCalc-Bench-v1.2")
    assert loads == [1] and clients[0]["restricted_data"] is False and calls


def _manifest_policy(tmp_path):
    (path,) = list(tmp_path.rglob("run_manifest_*.json"))
    return json.loads(path.read_text())["extra"]["data_policy"]


def test_manifest_records_the_data_declaration(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://user:secret@node4301:8000/v1?key=abc")
    _run(monkeypatch, tmp_path, [], provider="openai_compatible", dataset="datasets/mimic_calc")
    # hostname only: no credentials, port, path or query reach the manifest
    assert _manifest_policy(tmp_path) == {"restricted_data": True, "endpoint_host": "node4301",
                                          "endpoint_allowed": True}


def test_manifest_records_public_data_run(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, [], provider="openai", dataset="ncbi/MedCalc-Bench-v1.2")
    assert _manifest_policy(tmp_path) == {"restricted_data": False, "endpoint_host": "openai",
                                          "endpoint_allowed": True}


def test_env_flag_protects_a_dataset_whose_name_hides_mimic(monkeypatch, tmp_path):
    monkeypatch.setenv("BODHI_RESTRICTED_DATA", "1")
    with pytest.raises(RuntimeError, match="Restricted data"):
        _run(monkeypatch, tmp_path, [], provider="openai", dataset="datasets/cohort_x")
    monkeypatch.setenv("BODHI_RESTRICTED_DATA", "0")
    _run(monkeypatch, tmp_path, [], provider="openai", dataset="datasets/cohort_x")


class _Echo(BaseHTTPRequestHandler):
    def do_POST(self):  # a minimal chat-completions answer
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                           "choices": [{"index": 0, "finish_reason": "stop",
                                        "message": {"role": "assistant", "content": "ok"}}],
                           "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_real_client_reaches_a_local_server_but_not_the_openai_api(monkeypatch):
    """Through the real create_client: a local OpenAI-compatible server answers; the hosted API is refused."""
    from refinement.refiner import JudgeProvider, create_client
    server = HTTPServer(("127.0.0.1", 0), _Echo)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        client = create_client(provider=JudgeProvider.OPENAI_COMPATIBLE, restricted_data=True)
        out = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
        assert out.choices[0].message.content == "ok"
    finally:
        server.shutdown()
    with pytest.raises(RuntimeError, match="Restricted data"):
        create_client(provider=JudgeProvider.OPENAI, api_key="sk-test", restricted_data=True)


def test_dotenv_restricted_data_blocks_hosted_provider_before_work(monkeypatch, tmp_path):
    """BODHI_RESTRICTED_DATA=1 in .env must refuse hosted APIs before loading rows, writing files, or creating a client."""
    (tmp_path / ".env").write_text("BODHI_RESTRICTED_DATA=1\nOPENAI_API_KEY=sk-test\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BODHI_RESTRICTED_DATA", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    loads, clients, calls = [], [], []
    args = _args(tmp_path, provider="openai", dataset="datasets/cohort_x")
    _patch_main_dependencies(monkeypatch, tmp_path, args=args, rows=_rows(2), execute=lambda **k: calls.append(1))
    monkeypatch.setattr(harness, "load_hf_rows", lambda *a, **k: loads.append(1))
    monkeypatch.setattr(harness, "create_client", lambda **k: clients.append(k))

    with pytest.raises(RuntimeError, match="Restricted data"):
        harness.main()
    assert loads == [] and clients == [] and calls == []
    assert not (tmp_path / "output").exists()


def test_dotenv_restricted_data_blocks_real_create_client_in_runner(monkeypatch, tmp_path):
    """With the real create_client (no stub), BODHI_RESTRICTED_DATA=1 in .env must never create an OpenAI client."""
    from refinement.refiner import create_client as real_create_client

    (tmp_path / ".env").write_text("BODHI_RESTRICTED_DATA=1\nOPENAI_API_KEY=sk-test\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BODHI_RESTRICTED_DATA", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    calls = []
    args = _args(tmp_path, provider="openai", dataset="datasets/cohort_x")
    _patch_main_dependencies(monkeypatch, tmp_path, args=args, rows=_rows(2), execute=lambda **k: calls.append(1))
    monkeypatch.setattr(harness, "create_client", real_create_client)

    with pytest.raises(RuntimeError, match="Restricted data"):
        harness.main()
    assert calls == []


def test_dotenv_local_base_url_allows_mimic_run(monkeypatch, tmp_path):
    """A local OPENAI_COMPATIBLE_BASE_URL in .env must be loaded before the restricted-data check."""
    (tmp_path / ".env").write_text("OPENAI_COMPATIBLE_BASE_URL=http://127.0.0.1:8000/v1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)

    calls = []
    loads, clients = _run(monkeypatch, tmp_path, calls, provider="openai_compatible", dataset="datasets/mimic_calc")
    assert loads == [1] and clients[0]["restricted_data"] is True and calls
    assert _manifest_policy(tmp_path) == {
        "restricted_data": True,
        "endpoint_host": "127.0.0.1",
        "endpoint_allowed": True,
    }


def test_dotenv_restricted_data_passes_true_to_create_client_for_local_endpoint(monkeypatch, tmp_path):
    """When BODHI_RESTRICTED_DATA=1 comes from .env, create_client and the manifest receive restricted_data=True."""
    (tmp_path / ".env").write_text(
        "BODHI_RESTRICTED_DATA=1\nOPENAI_COMPATIBLE_BASE_URL=http://127.0.0.1:8000/v1\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BODHI_RESTRICTED_DATA", raising=False)
    monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)

    calls = []
    loads, clients = _run(monkeypatch, tmp_path, calls, provider="openai_compatible", dataset="datasets/cohort_x")
    assert loads == [1] and clients[0]["restricted_data"] is True and calls
    assert _manifest_policy(tmp_path) == {
        "restricted_data": True,
        "endpoint_host": "127.0.0.1",
        "endpoint_allowed": True,
    }


def test_explicit_env_and_cli_override_dotenv(monkeypatch, tmp_path):
    """Explicit environment variables and CLI flags must keep precedence over .env values."""
    (tmp_path / ".env").write_text(
        "BODHI_RESTRICTED_DATA=1\n"
        "OPENAI_COMPATIBLE_BASE_URL=https://api.openai.com/v1\n"
        "OPENAI_COMPATIBLE_MODEL=from-dotenv\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_COMPATIBLE_MODEL", raising=False)

    # Explicit BODHI_RESTRICTED_DATA=0 overrides .env for a public dataset
    monkeypatch.setenv("BODHI_RESTRICTED_DATA", "0")
    calls = []
    loads, clients = _run(monkeypatch, tmp_path / "pub", calls, provider="openai", dataset="datasets/cohort_x")
    assert loads == [1] and clients[0]["restricted_data"] is False and calls

    # Explicit OPENAI_COMPATIBLE_BASE_URL and CLI --model override .env for a MIMIC dataset
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:8000/v1")
    recorded_models = []
    args = _args(
        tmp_path / "mimic",
        provider="openai_compatible",
        dataset="datasets/mimic_calc",
        model="from-cli",
    )
    _patch_main_dependencies(
        monkeypatch,
        tmp_path / "mimic",
        args=args,
        rows=_rows(2),
        execute=lambda **k: _success_result(k["row"]),
    )
    orig_manifest = harness.create_run_manifest
    monkeypatch.setattr(
        harness,
        "create_run_manifest",
        lambda **kw: recorded_models.append(kw["model"]) or orig_manifest(**kw),
    )
    harness.main()
    assert recorded_models == ["from-cli"]
    assert _manifest_policy(tmp_path / "mimic") == {
        "restricted_data": True,
        "endpoint_host": "127.0.0.1",
        "endpoint_allowed": True,
    }
