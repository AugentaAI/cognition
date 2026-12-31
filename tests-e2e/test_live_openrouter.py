"""Optional metered provider probes. See the test README for opt-in instructions."""
from __future__ import annotations

import os

import pytest

from cognition.ng_wpc_p.llm_synthesizer import DEFAULT_MODEL
from cognition.llm_transport import auth_header, chat_policy, external_model_allowed, post_json

_LIVE = os.environ.get("AUGENTA_E2E_LIVE", "").strip().lower() in ("1", "true", "on", "yes")
LIVE_KEY = (os.environ.get("OPENROUTER_API_KEY")
            or os.environ.get("NEUROGENESIS_LLM_API_KEY") or "").strip()
MODEL = os.environ.get("AUGENTA_E2E_MODEL", "").strip() or DEFAULT_MODEL

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not (_LIVE and LIVE_KEY and external_model_allowed()),
                       reason="live OpenRouter test — set AUGENTA_E2E_LIVE=1 and "
                              "AUGENTA_ALLOW_EXTERNAL_MODEL=on and OPENROUTER_API_KEY to run (makes real, metered calls)"),
]


@pytest.fixture(autouse=True)
def _rate_limit_is_not_a_failure():
    """Report provider throttling separately from response validation failures."""
    try:
        yield
    except RuntimeError as e:
        if "429" in str(e) or "Too Many Requests" in str(e):
            pytest.skip(f"OpenRouter rate-limited this run: {e}")
        raise


@pytest.fixture
def live_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", LIVE_KEY)
    for stale in ("NEUROGENESIS_LLM_AZURE_ENDPOINT", "NEUROGENESIS_LLM_AZURE_API_KEY",
                  "NEUROGENESIS_LLM_ENDPOINT", "NEUROGENESIS_LLM_MODEL"):
        monkeypatch.delenv(stale, raising=False)
    monkeypatch.setenv("NEUROGENESIS_LLM_MODEL", MODEL)
    # The engram prose layer is off by default; the summarizer test needs it on.
    monkeypatch.setenv("NEUROGENESIS_LLM_PROSE", "on")
    for prefix in ("NEUROGENESIS", "WPC_P", "EIQP"):
        # Exercise each caller's shipped default, regardless of shell overrides.
        monkeypatch.delenv(f"{prefix}_LLM_REASONING_EFFORT", raising=False)
        monkeypatch.setenv(f"{prefix}_LLM_ZDR", "on")


def test_the_shipped_slug_exists(live_env):
    """Check that the configured model can answer a minimal request."""
    from cognition.ng_engine.llm import build_llm
    out = build_llm()("Reply with the single word OK.")
    assert out, f"{MODEL!r} returned nothing — check the slug against your OpenRouter model list"


def test_engram_prose_honours_its_output_contract(live_env):
    """The prose generator must return a parseable envelope and a usable summary."""
    from cognition.ng_engine import llm

    class _C:
        member_ids = ["a", "b"]

    class _O:
        def __init__(self, t):
            self.text = t

    summ = llm.build_llm_summarizer_from_env()
    replies = []
    generate = summ.generate
    summ.generate = lambda p: replies.append(generate(p)) or replies[-1]
    mem = summ.summarize(
        _C(), {"a": _O("the team deployed the container app to a registry"),
               "b": _O("the container app deploy pushed images to a registry")})
    assert llm._parse_prose_json(replies[0]) is not None, \
        f"the shipped model ignored the JSON envelope: {replies[0][:200]!r}"
    assert mem.summary, "expected a nonempty summary"
    assert not mem.summary.lower().startswith("statement"), \
        "the prompt's trailing 'Statement:' label leaked into the engram summary"


def test_wpc_synthesis_returns_parseable_claims(live_env, monkeypatch):
    """The schema contract, live. PROMPT_V2 states the envelope in prose and the parser reads
    `claims[].text/.class/.source_seqs`; a model that answers a near-miss schema yields zero
    claims from every span, which reads as "this corpus warranted none"."""
    monkeypatch.setenv("WPC_P_LLM_MODEL", MODEL)
    from cognition.ng_wpc_p.llm_synthesizer import resolve_synthesizer
    from cognition.ng_wpc_p.segment import segment_events

    unit = segment_events([
        {"kind": "msg", "role": "user", "seq": 1, "text": "Fix the failing test in auth.py"},
        {"kind": "tool", "role": "tool", "tool_name": "Bash", "seq": 2,
         "text": "pytest auth_test.py failed: AssertionError: expiry in seconds, not ms"},
    ])[-1]  # The tool result carries the failure; the first unit is only the user ask.
    res = resolve_synthesizer().synthesize(unit)
    assert res.claims, "no parseable claims from an unambiguously claim-worthy span"
    for c in res.claims:
        assert c.text.strip()
        assert c.cls in ("semantic", "procedural", "episodic", "prospective")
        assert set(c.source_seqs) <= set(unit.seqs), "source_seqs escaped the unit"


def test_the_answerer_answers_from_the_envelope_without_leaking_scaffolding(live_env, monkeypatch):
    """Use the supplied evidence without exposing internal identifiers or scores."""
    monkeypatch.setenv("EIQP_LLM_MODEL", MODEL)
    from cognition.engram_query.envelope import (ContextEnvelope, EngramFields,
                                                 ExperienceNodeFields)
    from cognition.engram_query.llm_answerer import resolve_answerer

    env = ContextEnvelope(
        query="how did we deploy?", matched_node_id="n1", match_score=2.292,
        engram=EngramFields(engram_id="e006", born_t="2026-01-01T00:00:00Z",
                            summary="deployed the app to a server", memory_class="procedural",
                            changelog=[], strength_history=[["2026-01-01T00:00:00Z", 2.292]],
                            contradiction=False, quality_verdict="good"),
        experience_nodes=[ExperienceNodeFields(
            node_id="n1", text="deployed the container app via a registry",
            timestamp="2026-01-01T00:00:00Z", members=[], frame={"class": "procedural"},
            metadata={})])
    answer = resolve_answerer().answer(env.query, env)
    assert "registry" in answer.lower(), \
        "did not answer from the envelope"
    lowered = answer.lower()
    for leak in ("e006", "2.292", "note 1"):
        assert leak not in lowered, f"leaked internal scaffolding {leak!r} into the answer"


def test_reasoning_effort_none_is_accepted_and_actually_suppresses_reasoning(live_env):
    """The native no-reasoning control must suppress billed reasoning tokens."""
    body = {"model": MODEL, **chat_policy("https://openrouter.ai/api/v1", "none", model=MODEL),
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Reply with the single word OK."}]}
    resp = post_json("https://openrouter.ai/api/v1/chat/completions", body,
                     auth_header(LIVE_KEY, mode="bearer"), timeout=120)
    usage = resp.get("usage") or {}
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    assert resp["choices"][0]["message"]["content"], "'none' produced no content"
    assert reasoning == 0, f"{MODEL!r} used {reasoning} reasoning tokens with reasoning disabled"
