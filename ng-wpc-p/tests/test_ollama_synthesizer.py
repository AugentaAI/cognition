from __future__ import annotations

import json

import pytest

from cognition.ng_wpc_p import prompts
from cognition.ng_wpc_p.model_io import render_messages
from cognition.ng_wpc_p.ollama_synthesizer import (DEFAULT_HOST, DEFAULT_MODEL, DEFAULT_TIMEOUT,
                                                   OllamaSynthesizer, resolve_ollama_synthesizer)
from cognition.ng_wpc_p.segment import segment_events

_ENV = ("OLLAMA_HOST", "WPC_P_OLLAMA_MODEL", "WPC_P_OLLAMA_TIMEOUT", "WPC_P_PROMPT_VERSION")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in _ENV:
        monkeypatch.delenv(var, raising=False)


def _unit(text: str = "ran pytest and it failed on an assertion"):
    (unit,) = segment_events([{"seq": 3, "kind": "msg", "role": "assistant", "text": text}])
    return unit


def _capturing(response):
    """An injected `_post` recording its call; `response` may be a dict or an Exception to raise."""
    calls = []

    def post(url, body, headers, timeout):
        calls.append({"url": url, "body": body, "headers": headers, "timeout": timeout})
        if isinstance(response, Exception):
            raise response
        return response
    return post, calls


def _ok(payload: dict) -> dict:
    return {"message": {"role": "assistant", "content": json.dumps(payload)}}


def test_request_shape():
    post, calls = _capturing(_ok({"claims": [
        {"text": "Running pytest failed on an assertion.", "class": "procedural",
         "source_seqs": [3]}]}))
    synth = OllamaSynthesizer(_post=post)
    result = synth.synthesize(_unit())

    (call,) = calls
    assert call["url"] == "http://localhost:11434/api/chat"
    assert call["body"]["model"] == DEFAULT_MODEL
    # `stream: false` is not cosmetic: a streamed reply arrives as newline-delimited fragments,
    # so the body would not be parseable JSON at all.
    assert call["body"]["stream"] is False
    # Ollama's structured-output flag — the local analogue of the gateway's response_format.
    assert call["body"]["format"] == "json"
    assert call["headers"] == {"Content-Type": "application/json"}
    assert "Ocp-Apim-Subscription-Key" not in call["headers"]   # a local daemon has no auth
    assert call["timeout"] == DEFAULT_TIMEOUT

    assert [c.text for c in result.claims] == ["Running pytest failed on an assertion."]
    assert result.claims[0].source_seqs == [3]


def test_uses_the_same_prompt_and_context_framing_as_the_hosted_backend():
    """`render_messages` is shared via `model_io`, so both transports send byte-identical bodies
    for the same unit — the property that makes an Ollama run informative about the real one."""
    post, calls = _capturing(_ok({"claims": []}))
    unit = _unit()
    OllamaSynthesizer(_post=post).synthesize(unit, context=["the file is auth.py"])
    assert calls[0]["body"]["messages"] == render_messages(unit, ["the file is auth.py"], prompts.DEFAULT_PROMPT_VERSION)


def test_reads_the_ollama_response_envelope_not_the_openai_one():
    """The one real difference between the transports. An OpenAI-shaped body must NOT parse."""
    post, _ = _capturing({"choices": [{"message": {"content": '{"claims": []}'}}]})
    with pytest.raises(RuntimeError, match="malformed Ollama"):
        OllamaSynthesizer(_post=post).synthesize(_unit())


def test_trailing_slash_on_host_does_not_double_the_path():
    post, calls = _capturing(_ok({"claims": []}))
    OllamaSynthesizer(host="http://ollama:11434/", _post=post).synthesize(_unit())
    assert calls[0]["url"] == "http://ollama:11434/api/chat"


def test_textless_unit_is_dropped_without_a_call():
    """Not a synthetic case: a tool event carrying `tool_name` but no text SURVIVES `_is_noise`
    (structure is meaningful — a textless Edit still means an edit happened), so it forms a unit
    whose `joined_text()` is empty. There is nothing for a model to restate, and paying for a
    call to learn that would be the waste this guard exists to avoid."""
    (unit,) = segment_events([{"seq": 4, "kind": "tool", "role": "tool",
                              "tool_name": "Edit", "text": ""}])
    assert unit.joined_text() == ""

    post, calls = _capturing(_ok({"claims": []}))
    result = OllamaSynthesizer(_post=post).synthesize(unit)

    assert calls == [], "a textless span must not cost a model call"
    assert result.claims == [] and result.dropped_as_noise == [4]


@pytest.mark.parametrize("bad", ["not json at all", "[1, 2, 3]", ""])
def test_non_object_json_raises_rather_than_returning_zero_claims(bad):
    """Same posture as LlmSynthesizer: "the call broke" must stay distinguishable from "this span
    genuinely warranted no claim", or the fallback ladder cannot tell them apart."""
    post, _ = _capturing({"message": {"content": bad}})
    with pytest.raises(RuntimeError, match="Ollama /api/chat"):
        OllamaSynthesizer(_post=post).synthesize(_unit())


def test_transport_failure_raises():
    post, _ = _capturing(RuntimeError("Ollama /api/chat call to 'x' failed: refused"))
    with pytest.raises(RuntimeError, match="failed"):
        OllamaSynthesizer(_post=post).synthesize(_unit())


# --------------------------------------------------------------------------- resolution

def test_resolve_defaults_need_no_configuration():
    """Unlike `resolve_synthesizer`, this NEVER raises for missing config: a local daemon at the
    default host is a sensible default in a way a paid external endpoint is not. A daemon that
    isn't running surfaces as a RuntimeError from the first call — what the ladder is for."""
    synth = resolve_ollama_synthesizer()
    assert (synth.host, synth.model, synth.timeout) == (DEFAULT_HOST, DEFAULT_MODEL,
                                                        DEFAULT_TIMEOUT)


def test_resolve_reads_the_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama:11434")
    monkeypatch.setenv("WPC_P_OLLAMA_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("WPC_P_OLLAMA_TIMEOUT", "45")
    synth = resolve_ollama_synthesizer()
    assert (synth.host, synth.model, synth.timeout) == ("http://ollama:11434", "qwen2.5:7b", 45.0)


def test_resolve_falls_back_on_an_unparseable_timeout(monkeypatch):
    monkeypatch.setenv("WPC_P_OLLAMA_TIMEOUT", "soon")
    assert resolve_ollama_synthesizer().timeout == DEFAULT_TIMEOUT


def test_resolve_honors_an_explicit_spec_over_the_env(monkeypatch):
    monkeypatch.setenv("WPC_P_OLLAMA_MODEL", "from-env")
    assert resolve_ollama_synthesizer({"model": "from-caller"}).model == "from-caller"


def test_the_default_transport_needs_no_external_model_acknowledgement(monkeypatch):
    import urllib.request

    from cognition.ng_wpc_p.ollama_synthesizer import _http_post

    from cognition.llm_transport import PLATFORM_ENV
    for var in (PLATFORM_ENV, "WPC_P_ALLOW_EXTERNAL_MODEL"):
        monkeypatch.delenv(var, raising=False)

    class _Resp:
        def read(self):
            return json.dumps(_ok({"claims": []})).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **k: _Resp())
    out = _http_post("http://localhost:11434/api/chat", {}, {}, 5.0)
    assert out["message"]["role"] == "assistant"
