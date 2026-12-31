"""Observe actual provider attempts at the wire without exporting their payloads."""
import io
import json
import urllib.error

import pytest
from cognition.llm_transport import post_json, retrying, set_telemetry_hooks, stream_json
import cognition.llm_transport.transport as transport


@pytest.fixture
def observed():
    records = []
    set_telemetry_hooks(None, None, lambda *args: records.append(args))
    yield records
    set_telemetry_hooks(None, None)


def response(value, kind="application/json"):
    result = io.BytesIO(value if isinstance(value, bytes) else json.dumps(value).encode())
    result.headers = {"Content-Type": kind}
    return result


@pytest.mark.parametrize("payload,usage", [
    ({"usage": {"prompt_tokens": 17, "completion_tokens": 4}}, {"input": 17, "output": 4}),
    ({"usage": {"input_tokens": 17, "output_tokens": 0}}, {"input": 17, "output": 0}),
    ({"prompt_eval_count": 12, "eval_count": 3}, {"input": 12, "output": 3}),
    ({"usage": {"prompt_tokens": 10}}, {"input": 10}),
    ({"usage": {"prompt_tokens": True, "completion_tokens": -1}}, {}),
    ({"usage": {"prompt_tokens": "10", "completion_tokens": 4.5}}, {}),
    ({"error": None, "usage": {"input_tokens": 17, "output_tokens": 4}}, {"input": 17, "output": 4}),
    ({}, {}),
])
def test_provider_usage_is_reported_once_and_missing_is_unknown(monkeypatch, observed, payload, usage):
    payload["content"] = "PRIVATE ANSWER"
    monkeypatch.setattr(transport, "_open_request", lambda *a, **kw: response(payload))
    assert post_json("http://local/api/chat", {}, {}, 1, local_only=True) == payload
    assert len(observed) == 1
    label, elapsed, outcome, reported = observed[0]
    assert elapsed >= 0 and outcome == "succeeded" and reported == usage
    assert "PRIVATE" not in repr(observed)


def test_retries_observe_every_attempt_including_failure(monkeypatch, observed):
    attempts = []
    def opened(*a, **kw):
        attempts.append(1)
        if len(attempts) == 1:
            raise urllib.error.URLError("PRIVATE FAILURE")
        return response({"usage": {"prompt_tokens": 9, "completion_tokens": 2}})
    monkeypatch.setattr(transport, "_open_request", opened)
    retrying(lambda: post_json("http://local/api/chat", {}, {}, 1, local_only=True), retries=1, sleep=lambda _: None)
    assert [(row[2], row[3]) for row in observed] == [("failed", {}), ("succeeded", {"input": 9, "output": 2})]
    assert "PRIVATE" not in repr(observed)


def test_stream_usage_is_cumulative_and_not_counted_per_chunk(monkeypatch, observed):
    payload = b'data: {"choices": [{"delta": {"content": "PRIVATE"}}]}\n\ndata: {"usage": {"prompt_tokens": 12, "completion_tokens": 3}}\n\ndata: {"usage": {"prompt_tokens": 12, "completion_tokens": 3}}\n\ndata: [DONE]\n\n'
    monkeypatch.setattr(transport, "_open_request", lambda *a, **kw: response(payload, "text/event-stream"))
    assert len(list(stream_json("http://local/api/chat", {}, {}, 1, local_only=True))) == 3
    assert len(observed) == 1
    assert observed[0][2:] == ("succeeded", {"input": 12, "output": 3})
    assert "PRIVATE" not in repr(observed)


def test_cancelled_or_truncated_stream_never_claims_success(monkeypatch, observed):
    monkeypatch.setattr(transport, "_open_request", lambda *a, **kw: response(b'data: {"n": 1}\n\n', "text/event-stream"))
    stream = stream_json("http://local/api/chat", {}, {}, 1, local_only=True)
    next(stream); stream.close()
    list(stream_json("http://local/api/chat", {}, {}, 1, local_only=True))
    assert [row[2] for row in observed] == ["cancelled", "incomplete"]


@pytest.fixture
def external(monkeypatch):
    records = []
    monkeypatch.setenv("AUGENTA_ALLOW_EXTERNAL_MODEL", "on")
    set_telemetry_hooks(None, None, external_observer=lambda *args: records.append(args))
    yield records
    set_telemetry_hooks(None, None)


def test_external_counts_all_three_429_attempts(monkeypatch, external):
    def refused(*args, **kwargs):
        raise urllib.error.HTTPError("https://openrouter.ai/api/v1/chat/completions", 429,
                                     "PRIVATE", {}, io.BytesIO(b'{}'))
    monkeypatch.setattr(transport, "_open_request", refused)
    with pytest.raises(transport.TransportError):
        retrying(lambda: list(stream_json("https://openrouter.ai/api/v1/chat/completions", {}, {}, 1)),
                 retries=2, sleep=lambda _: None)
    assert external == [("openrouter", "started"), ("openrouter", "http_429")] * 3


def test_external_timeout_is_separate_from_other_transport_failures(monkeypatch, external):
    def timed_out(*args, **kwargs):
        raise urllib.error.URLError(TimeoutError("PRIVATE"))
    monkeypatch.setattr(transport, "_open_request", timed_out)
    with pytest.raises(transport.TransportError):
        post_json("https://openrouter.ai/api/v1/embeddings", {}, {}, 1, label="embeddings")
    assert external == [("openrouter", "started"), ("openrouter", "timeout")]


def test_in_band_429_is_failed_even_when_the_consumer_closes_the_stream(monkeypatch, external):
    monkeypatch.setattr(transport, "_open_request", lambda *a, **kw: response(
        b'data: {"error":{"code":429,"message":"PRIVATE"}}\n\n', "text/event-stream"))
    stream = stream_json("https://openrouter.ai/api/v1/chat/completions", {}, {}, 1)
    next(stream)
    stream.close()
    assert external == [("openrouter", "started"), ("openrouter", "http_429")]


def test_truncated_stream_and_malformed_response_have_explicit_causes(monkeypatch, external):
    monkeypatch.setattr(transport, "_open_request", lambda *a, **kw: response(
        b'data: {"n":1}\n\n', "text/event-stream"))
    list(stream_json("https://openrouter.ai/api/v1/chat/completions", {}, {}, 1))
    monkeypatch.setattr(transport, "_open_request", lambda *a, **kw: response(b'PRIVATE'))
    with pytest.raises(transport.TransportError):
        post_json("https://openrouter.ai/api/v1/chat/completions", {}, {}, 1)
    assert external == [("openrouter", "started"), ("openrouter", "incomplete"),
                        ("openrouter", "started"), ("openrouter", "invalid_response")]
