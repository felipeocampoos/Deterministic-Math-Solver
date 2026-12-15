"""call_model when a completion carries no final content (content=None).

A reasoning model that spends its whole completion budget on reasoning returns content=None. The runner retries as for
any failed call; when every attempt comes back empty it records an empty prediction instead of raising, so one case can
neither stop a run nor be retried without bound across resumes. Other errors still raise.
"""
from types import SimpleNamespace

import pytest

import run_medcalc_bench_free_text as runner


def _response(content, finish_reason="stop"):
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)], usage=None)


class _Client:
    def __init__(self, outcomes):
        self._outcomes = list(outcomes)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **_kwargs):
        outcome = self._outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _call(client, attempts=3, telemetry=None):
    return runner.call_model(
        client, "some-model", "prompt", attempts, 0.0, temperature=0.0, max_tokens=16, telemetry=telemetry
    )


def test_all_attempts_empty_returns_empty_prediction():
    client = _Client([_response(None, "length")] * 3)
    telemetry = {}
    assert _call(client, telemetry=telemetry) == ""
    assert client.calls == 3
    assert telemetry["finish_reason"] == "length"


def test_empty_then_content_returns_content():
    client = _Client([_response(None, "length"), _response("  42 \n")])
    assert _call(client) == "42"
    assert client.calls == 2


def test_other_errors_still_raise():
    client = _Client([RuntimeError("connection reset")] * 3)
    with pytest.raises(RuntimeError):
        _call(client)
    assert client.calls == 3


def test_mixed_empty_and_error_raises_last_error():
    client = _Client([_response(None, "length"), RuntimeError("connection reset"), _response(None, "length")])
    with pytest.raises(AttributeError):
        _call(client)
    assert client.calls == 3
