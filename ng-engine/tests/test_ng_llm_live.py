"""Optional metered checks against an explicitly configured chat endpoint.

These tests run only if NG_LIVE_LLM=1 and both NEUROGENESIS_LLM_ENDPOINT
and NEUROGENESIS_LLM_API_KEY are set. The module captures settings before the
offline suite's autouse fixture clears them and restores them only for live_env.
"""
from __future__ import annotations

import os

import pytest

from cognition.ng_engine.llm import DEFAULT_MODEL, _normalize_endpoint

ENDPOINT_VAR = "NEUROGENESIS_LLM_ENDPOINT"
KEY_VAR = "NEUROGENESIS_LLM_API_KEY"

_RAW_ENDPOINT = (os.environ.get(ENDPOINT_VAR) or "").strip()
_REAL_ENDPOINT = _normalize_endpoint(_RAW_ENDPOINT)
_REAL_KEY = (os.environ.get(KEY_VAR) or "").strip()
_REAL_MODEL = (os.environ.get("NEUROGENESIS_LLM_MODEL") or "").strip() or DEFAULT_MODEL
#: Restore explicitly configured generation settings for live tests only.
_REAL_TUNING = {var: os.environ[var] for var in ("NEUROGENESIS_LLM_REASONING_EFFORT",
                                                 "NEUROGENESIS_LLM_TIMEOUT",
                                                 "NEUROGENESIS_LLM_MAX_TOKENS",
                                                 "NEUROGENESIS_LLM_GATE")
                if os.environ.get(var)}

_OPTED_IN = os.environ.get("NG_LIVE_LLM") == "1"

pytestmark = [
    pytest.mark.skipif(not _OPTED_IN,
                       reason="live LLM test: set NG_LIVE_LLM=1 to opt in (makes metered calls)"),
    pytest.mark.skipif(not (_REAL_ENDPOINT and _REAL_KEY),
                       reason=f"live LLM test: {ENDPOINT_VAR} and {KEY_VAR} must be configured"),
]


@pytest.fixture
def live_env(monkeypatch):
    """Restore the REAL credentials into os.environ, overriding conftest's autouse stripper.

    Autouse fixtures resolve first, so this one — explicitly requested — wins for these tests
    only. Nothing else in the suite can see these values.

    RETURNS NOTHING, deliberately. pytest renders every fixture's value in the header of a failure
    report, so returning the key here would print it to stdout/CI logs on any failing test. The
    tests read the module-level constants directly instead; this fixture only mutates the
    environment.

    The endpoint goes back in RAW, deliberately: the engine's own normalization is part of what a
    live run should be proving, so handing it the pre-normalized base would test a value nobody
    configures.
    """
    monkeypatch.setenv(ENDPOINT_VAR, _RAW_ENDPOINT)
    monkeypatch.setenv(KEY_VAR, _REAL_KEY)
    for var, value in _REAL_TUNING.items():                       # effort/timeout/max-tokens/gate
        monkeypatch.setenv(var, value)
    monkeypatch.delenv("NEUROGENESIS_LLM_MODEL", raising=False)   # the model is passed explicitly


def test_endpoint_resolves_to_a_usable_base_over_https():
    from urllib.parse import urlsplit

    endpoint = urlsplit(_REAL_ENDPOINT)
    assert endpoint.scheme == "https" and endpoint.hostname
    assert not endpoint.path.rstrip("/").lower().endswith("/chat/completions")


def test_configured_model_is_selected(live_env):
    """Check the configured model before sending the probe."""
    from cognition.ng_engine.llm import build_llm

    gen = build_llm(_REAL_MODEL)
    assert gen is not None
    assert gen.identity["model"] == _REAL_MODEL


def test_engine_transport_returns_real_prose(live_env):
    """Verify that the configured endpoint and model return a non-empty reply."""
    from cognition.ng_engine.llm import build_llm

    gen = build_llm(_REAL_MODEL)
    assert gen is not None, ("the engine refused to build a generator — half-configured env or a "
                             "plaintext endpoint (it warns on stderr; see the config test above)")
    out = gen("Reply with the single word OK.")
    assert out.strip(), (
        f"deployment {_REAL_MODEL!r} returned EMPTY content. The transport degrades silently, so "
        f"the HTTP cause is on stderr above — most often a 404 (deployment name), 401/403 (key), "
        f"429 (quota), or 400 (this deployment isn't reasoning-class and rejects "
        f"`reasoning_effort`). This is exactly the state that makes every engram "
        f"prose_source='extractive'.")


def test_live_prose_passes_the_grounding_gate(live_env):
    """One rung above transport: real model output must survive the entailment gate that guards
    every engram summary. A deployment that answers but whose prose the gate always rejects is
    still a broken prose layer — `prose_source` would read 'extractive' on every engram.
    """
    from cognition.ng_engine.llm import LexicalEntailment, LlmSummarizer, build_llm

    class _Obs:
        def __init__(self, text):
            self.text = text

    class _Cluster:
        def __init__(self, member_ids):
            self.member_ids = member_ids

    obs = {"a": _Obs("cache embedding results on hot paths"),
           "b": _Obs("memoize vector lookups to avoid recompute")}
    gen = build_llm(_REAL_MODEL)
    # Same guard its sibling above gets, for the same reason: the module-level gates only assert
    # the credentials are PRESENT, so a rejected endpoint yields generate=None and `summarize`
    # would raise a bare TypeError instead of naming the config fault.
    assert gen is not None, ("the engine refused to build a generator — half-configured env or a "
                             "plaintext endpoint (it warns on stderr; see the config test above)")
    summ = LlmSummarizer(generate=gen, gate=LexicalEntailment())
    result = summ.summarize(_Cluster(["a", "b"]), obs)
    assert result.summary.strip(), (
        "the live model produced prose the grounding gate REJECTED (fabrication or negation "
        "reversal), so the engine fell back to the extractive summary. The deployment reaches the "
        "network but is unusable for engram prose as configured.")
