"""Check the shared chat-completions request format across all three callers."""
from __future__ import annotations

import pytest

from cognition.engram_query import llm_answerer as EQ
from cognition.ng_engine import llm as NG
from cognition.ng_wpc_p import llm_synthesizer as WPC

@pytest.fixture(autouse=True)
def allow_stubbed_model_calls(monkeypatch):
    # Every HTTP call in this file uses an injected stub.
    monkeypatch.setenv("AUGENTA_ALLOW_EXTERNAL_MODEL", "on")


ALL_SITES = (
    pytest.param(NG, id="ng-engine.llm"),
    pytest.param(WPC, id="ng-wpc-p.llm_synthesizer"),
    pytest.param(EQ, id="engram-query.llm_answerer"),
)


@pytest.mark.parametrize("mod", ALL_SITES)
def test_every_site_defaults_to_the_same_openrouter_base(mod):
    assert mod.DEFAULT_ENDPOINT == "https://openrouter.ai/api/v1"


@pytest.mark.parametrize("mod", ALL_SITES)
def test_every_site_defaults_to_a_namespaced_slug(mod):
    """OpenRouter uses vendor/model identifiers."""
    assert "/" in mod.DEFAULT_MODEL, f"{mod.__name__} default slug is not namespaced"
    assert mod.DEFAULT_MODEL == "nvidia/nemotron-3.5-lightning"


#: Header and route values that nothing on the other end implements any more.
_RETIRED = ("Ocp-Apim-Subscription-Key", "/openai/v1/chat/completions", "azure.com",
            "api-version")


def _live_string_literals(mod) -> list[str]:
    """Collect string constants excluding docstrings."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(mod))
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None) or []
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                docstrings.add(id(body[0].value))
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in docstrings]


@pytest.mark.parametrize("mod", ALL_SITES)
def test_no_site_can_put_a_retired_gateway_or_azure_value_on_the_wire(mod):
    """Keep unrelated API routes and headers out of the request."""
    offenders = [(lit, bad) for lit in _live_string_literals(mod)
                 for bad in _RETIRED if bad in lit]
    assert not offenders, f"{mod.__name__} still carries retired wire values: {offenders}"


def test_reasoning_defaults_differ_per_task_and_that_is_deliberate():
    """Engram synthesis and recall enable reasoning; extraction keeps it off."""
    assert WPC.DEFAULT_REASONING_EFFORT == "none"
    assert NG.DEFAULT_REASONING_EFFORT == "high"
    assert EQ.DEFAULT_REASONING_EFFORT == "high"


def test_ng_engine_sends_bearer_to_the_default_base(monkeypatch):
    calls = []
    monkeypatch.setattr(NG, "_http_post_json",
                        lambda url, body, headers, timeout: calls.append((url, body, headers))
                        or {"choices": [{"message": {"content": "ok"}}]})
    monkeypatch.setenv("NEUROGENESIS_LLM_API_KEY", "sk-test")
    NG.build_llm()("p")
    url, body, headers = calls[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    # `Content-Type` comes from the shared `auth_header` now; urllib set it implicitly before.
    assert headers["Authorization"] == "Bearer sk-test"
    assert headers["Content-Type"] == "application/json"
    assert body["reasoning"] == {"effort": "high"}
    assert body["provider"] == {"zdr": True, "data_collection": "deny", "only": ["coreweave", "deepinfra"], "order": ["coreweave", "deepinfra"], "allow_fallbacks": True}
    assert "reasoning_effort" not in body


def test_wpc_synthesizer_sends_bearer_to_the_default_base():
    calls = []

    def post(url, body, headers, timeout):
        calls.append((url, body, headers))
        return {"choices": [{"message": {"content": '{"claims": [], "dropped_as_noise": []}'}}]}

    from cognition.ng_wpc_p.segment import segment_events
    unit = segment_events([{"kind": "msg", "role": "user", "seq": 1, "text": "fix the test"}])[0]
    WPC.LlmSynthesizer(endpoint=WPC.DEFAULT_ENDPOINT, api_key="k", _post=post).synthesize(unit)
    url, body, headers = calls[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert headers["Authorization"] == "Bearer k"
    assert body["reasoning"] == {"enabled": False}
    # The synthesizer's first request is pinned to CoreWeave, privacy fields intact.
    assert body["provider"] == {"zdr": True, "data_collection": "deny", "only": ["coreweave"], "order": ["coreweave"], "allow_fallbacks": False, "require_parameters": True}
    assert "reasoning_effort" not in body


def test_answerer_sends_bearer_to_the_default_base(_envelope=None):
    from cognition.engram_query.envelope import (ContextEnvelope, EngramFields,
                                                 ExperienceNodeFields)
    calls = []

    def post(url, body, headers, timeout):
        calls.append((url, body, headers))
        return {"choices": [{"message": {"content": "ok"}}]}

    env = ContextEnvelope(
        query="q", matched_node_id="n1", match_score=0.9,
        engram=EngramFields(engram_id="e1", born_t="2026-01-01T00:00:00Z", summary="s",
                            memory_class="semantic", changelog=[], strength_history=[],
                            contradiction=False, quality_verdict="good"),
        experience_nodes=[ExperienceNodeFields(
            node_id="n1", text="t", timestamp="2026-01-01T00:00:00Z", members=[], frame={},
            metadata={})])
    EQ.LlmAnswerer(endpoint=EQ.DEFAULT_ENDPOINT, api_key="k", _post=post).answer("q", env)
    url, body, headers = calls[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert headers["Authorization"] == "Bearer k"
    assert body["reasoning"] == {"effort": "high"}
    assert body["provider"] == {"zdr": True, "data_collection": "deny", "only": ["coreweave", "deepinfra"], "order": ["coreweave", "deepinfra"], "allow_fallbacks": True}
    assert "reasoning_effort" not in body


@pytest.mark.parametrize("legacy", ["NEUROGENESIS_LLM_AZURE_ENDPOINT",
                                    "NEUROGENESIS_LLM_AZURE_API_KEY"])
def test_the_azure_variables_cannot_silently_enable_anything(monkeypatch, capsys, legacy):
    """Unrelated credentials must not enable model calls."""
    monkeypatch.setenv(legacy, "x")
    assert NG.build_llm() is None
    assert "IGNORED" in capsys.readouterr().err


def test_a_plaintext_endpoint_is_refused_not_downgraded(monkeypatch, capsys):
    monkeypatch.setenv("NEUROGENESIS_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("NEUROGENESIS_LLM_ENDPOINT", "http://openrouter.ai/api/v1")
    assert NG.build_llm() is None
    assert "https" in capsys.readouterr().err


def test_the_generic_key_serves_every_site(monkeypatch):
    """One OPENROUTER_API_KEY, three packages, three prefixes. If any site stops honoring the
    fallback, a working shell silently half-enables the pipeline."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-generic")
    assert WPC.resolve_synthesizer().api_key == "sk-generic"
    assert EQ.resolve_answerer().api_key == "sk-generic"
    assert NG.build_llm() is not None
