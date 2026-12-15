"""MIMIC data never go to a third-party API (decision of 15 Nov 2026)."""
import os

import pytest

from refinement.refiner import (JudgeProvider, _is_local_host, create_client, ensure_endpoint_allowed,
                                is_restricted_dataset_path)


@pytest.fixture(autouse=True)
def _restore_dotenv_vars():
    tracked = ("BODHI_RESTRICTED_DATA", "OPENAI_API_KEY", "OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_MODEL")
    before = {key: os.environ.get(key) for key in tracked}
    yield
    for key, value in before.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.mark.parametrize("provider", [JudgeProvider.OPENAI, JudgeProvider.DEEPSEEK])
def test_hosted_apis_are_refused_for_restricted_data(provider):
    with pytest.raises(RuntimeError, match="Restricted data"):
        ensure_endpoint_allowed(provider, True)
    with pytest.raises(RuntimeError):
        create_client(provider=provider, api_key="x", restricted_data=True)


@pytest.mark.parametrize("url,ok", [("http://node1234:8000/v1", True), ("http://127.0.0.1:8000/v1", True),
                                    ("http://10.1.2.3:8000/v1", True), ("https://api.openai.com/v1", False),
                                    ("https://example.com/v1", False)])
def test_openai_compatible_only_local(monkeypatch, url, ok):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", url)
    if ok:
        ensure_endpoint_allowed(JudgeProvider.OPENAI_COMPATIBLE, True)
    else:
        with pytest.raises(RuntimeError):
            ensure_endpoint_allowed(JudgeProvider.OPENAI_COMPATIBLE, True)


def test_public_data_unaffected_and_env_flag(monkeypatch):
    ensure_endpoint_allowed(JudgeProvider.OPENAI, False)
    monkeypatch.setenv("BODHI_RESTRICTED_DATA", "1")
    with pytest.raises(RuntimeError):
        create_client(provider=JudgeProvider.OPENAI, api_key="x")


def test_mimic_paths_are_detected():
    assert is_restricted_dataset_path("datasets/mimic_calc_v2/cases.csv")
    assert not is_restricted_dataset_path("datasets/generated/medcalc_bench/test_all.csv")


@pytest.mark.parametrize("url", [
    "http://127.0.0.1@evil.com/v1", "http://evil.com#127.0.0.1", "http://evil.com/?h=127.0.0.1",
    "127.0.0.1:8000/v1", "", "http://evil.mit.edu.attacker.com/v1", "http://api.openai.com./v1",
    "http://127.0.0.1.evil.com/v1", "http://172.32.0.1/v1", "http://printer.local/v1", "http://notmit.edu/v1",
    "https://api.deepseek.com", "http://localhost.localdomain/v1",
    # IPv6 literals and dotless IPv4 forms are IPs, not "bare node names" (review of #260)
    "http://[2001:4860:4860::8888]/v1", "http://[2606:4700:4700::1111]:8000/v1", "http://[::ffff:8.8.8.8]/v1",
    "http://134744072/v1", "http://0x08080808/v1",
    # Unspecified, link-local (including cloud metadata), and broadcast/reserved IPs are refused
    "http://0.0.0.0:8000/v1", "http://[::]:8000/v1", "http://[::ffff:0.0.0.0]:8000/v1",
    # 6to4 and Teredo tunnel to public IPv4; documentation, benchmarking and "this network" ranges are not local
    "http://[2002:0808:0808::1]/v1", "http://[2001::1]/v1", "http://[2001:0:4136:e378:8000:63bf:3fff:fdd2]/v1",
    "http://0.1.2.3/v1", "http://192.0.2.1/v1", "http://198.18.0.1/v1", "http://203.0.113.1/v1", "http://100.64.0.1/v1",
    "http://169.254.169.254/latest/meta-data", "http://169.254.0.1:8000/v1",
    "http://[::ffff:169.254.169.254]/v1", "http://[fe80::1]/v1", "http://255.255.255.255/v1",
    # RFC 952/1123 trailing/leading hyphens and malformed labels are refused
    "http://foo-/v1", "http://a-/v1", "http://-foo/v1", "http://foo-.local/v1",
    "http://foo-.mit.edu/v1", "http://-foo.mit.edu/v1", "http://.mit.edu/v1", "http://a..mit.edu/v1",
    f"http://{'a' * 64}/v1",
])
def test_tricky_urls_are_refused(monkeypatch, url):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", url)
    with pytest.raises(RuntimeError, match="Restricted data"):
        ensure_endpoint_allowed(JudgeProvider.OPENAI_COMPATIBLE, True)


@pytest.mark.parametrize("url", ["http://LOCALHOST:8000/v1", "http://[::1]:8000/v1", "http://node7/v1",
                                 "http://a/v1", "http://evil.com:80@127.0.0.1/v1",
                                 "http://gpu-node.mit.edu:8000/v1", "http://a.mit.edu:8000/v1",
                                 "http://vllm-node.cluster.mit.edu:8000/v1",
                                 "http://172.16.0.1:8000/v1", "http://172.31.255.1:8000/v1",
                                 "http://192.168.1.5:8000/v1", "http://[fd00::1]:8000/v1",
                                 "http://[::ffff:10.1.2.3]/v1", "http://gpu-node-12:8000/v1"])
def test_local_urls_are_accepted(monkeypatch, url):
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", url)
    ensure_endpoint_allowed(JudgeProvider.OPENAI_COMPATIBLE, True)


@pytest.mark.parametrize("host,expected", [
    ("a", True),
    ("node-1", True),
    ("a.mit.edu", True),
    ("vllm-node.cluster.mit.edu", True),
    ("foo-", False),
    ("-foo", False),
    ("foo-.local", False),
    ("foo-.mit.edu", False),
    ("0.1.2.3", False),
    ("134744072", False),
    ("0x08080808", False),
])
def test_is_local_host_rfc1123_labels(host, expected):
    assert _is_local_host(host) is expected


def test_huggingface_local_is_always_allowed():
    ensure_endpoint_allowed(JudgeProvider.HUGGINGFACE_LOCAL, True)


def test_unset_base_url_is_refused_for_restricted_data(monkeypatch):
    monkeypatch.delenv("OPENAI_COMPATIBLE_BASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="Restricted data"):
        ensure_endpoint_allowed(JudgeProvider.OPENAI_COMPATIBLE, True)


def test_create_client_honors_dotenv_restricted_data_flag(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("BODHI_RESTRICTED_DATA=1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BODHI_RESTRICTED_DATA", raising=False)
    with pytest.raises(RuntimeError, match="Restricted data"):
        create_client(provider=JudgeProvider.OPENAI, api_key="x")


@pytest.mark.parametrize("value", ["1", "true", "True", "TRUE", "yes", "on", " 1", "2", "anything"])
def test_restricted_flag_fails_closed(monkeypatch, value):
    monkeypatch.setenv("BODHI_RESTRICTED_DATA", value)
    with pytest.raises(RuntimeError, match="Restricted data"):
        create_client(provider=JudgeProvider.OPENAI, api_key="x")


@pytest.mark.parametrize("value", ["0", "false", "False", "no", "off", " 0 ", ""])
def test_restricted_flag_off_values_allow_public_data(monkeypatch, value):
    monkeypatch.setenv("BODHI_RESTRICTED_DATA", value)
    assert create_client(provider=JudgeProvider.OPENAI, api_key="x") is not None
    assert create_client(provider=JudgeProvider.OPENAI, api_key="x", restricted_data=False) is not None


@pytest.mark.parametrize("value", ["1", "true", "yes"])
def test_create_client_explicit_false_still_fails_closed_when_env_active(monkeypatch, value):
    monkeypatch.setenv("BODHI_RESTRICTED_DATA", value)
    with pytest.raises(RuntimeError, match="Restricted data"):
        create_client(provider=JudgeProvider.OPENAI, api_key="x", restricted_data=False)
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://api.openai.com/v1")
    with pytest.raises(RuntimeError, match="Restricted data"):
        create_client(provider=JudgeProvider.OPENAI_COMPATIBLE, api_key="x", restricted_data=False)
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:8000/v1")
    assert create_client(provider=JudgeProvider.OPENAI_COMPATIBLE, restricted_data=False) is not None


def test_create_client_explicit_false_still_fails_closed_when_dotenv_active(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("BODHI_RESTRICTED_DATA=1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BODHI_RESTRICTED_DATA", raising=False)
    with pytest.raises(RuntimeError, match="Restricted data"):
        create_client(provider=JudgeProvider.OPENAI, api_key="x", restricted_data=False)
