"""NG LLM prose layer — entailment gate, env-gating, and the summarizer contract.

All offline: the generator is stubbed, so no network is touched. Verifies that the layer is OFF
unless the key is configured, that prose is UNGATED by default, and that the opt-in
lexical gate still grounds faithful prose and rejects fabrication/negation-reversal when selected.
"""
import json

import pytest

from cognition.ng_engine import llm
from cognition.ng_engine.llm import (LexicalEntailment, LlmSummarizer, build_llm,
                                     build_llm_summarizer_from_env)

ENDPOINT = "NEUROGENESIS_LLM_ENDPOINT"
API_KEY = "NEUROGENESIS_LLM_API_KEY"


def test_lexical_gate_grounds_and_catches_negation():
    gate = LexicalEntailment()
    supporting = ["always cache embedding results on hot paths", "memoize vector lookups"]
    entail, contradict = gate("cache embedding results on hot paths", supporting)
    assert entail == 1.0 and contradict == 0.0
    e2, _ = gate("launch a rocket to the moon", supporting)      # ungrounded → low entailment
    assert e2 < 0.5
    _, c3 = gate("never cache embedding results", supporting)    # explicit negation reversal
    assert c3 == 1.0
    assert gate("", supporting) == (0.0, 0.0)


def test_llm_disabled_without_credentials(monkeypatch):
    monkeypatch.delenv(ENDPOINT, raising=False)
    monkeypatch.delenv(API_KEY, raising=False)
    assert build_llm() is None
    assert build_llm_summarizer_from_env() is None


def test_llm_enabled_with_endpoint_and_key(monkeypatch):
    monkeypatch.setenv(ENDPOINT, "https://model.example")
    monkeypatch.setenv(API_KEY, "sk-test")
    monkeypatch.delenv("NEUROGENESIS_LLM_GATE", raising=False)
    summ = build_llm_summarizer_from_env()               # builds the generator; never calls it (no network)
    assert summ is not None
    assert summ.gate is None                             # ungated by default
    assert callable(summ.generate)


@pytest.mark.parametrize("value", ["off", "none", "OFF", ""])
def test_gate_env_off_is_ungated(monkeypatch, value):
    monkeypatch.setenv(API_KEY, "sk-test")
    monkeypatch.setenv("NEUROGENESIS_LLM_GATE", value)
    assert build_llm_summarizer_from_env().gate is None


def test_gate_env_lexical_opts_in(monkeypatch):
    monkeypatch.setenv(API_KEY, "sk-test")
    monkeypatch.setenv("NEUROGENESIS_LLM_GATE", "lexical")
    summ = build_llm_summarizer_from_env()
    assert isinstance(summ.gate, LexicalEntailment) and summ.entail_threshold == 0.15


def test_gate_env_nli_unavailable_disables_the_layer(monkeypatch, capsys):
    """A requested gate that cannot be built must disable generation."""
    def missing():
        raise ImportError("no transformers")
    monkeypatch.setattr(llm, "hf_nli", missing)
    monkeypatch.setenv(API_KEY, "sk-test")
    monkeypatch.setenv("NEUROGENESIS_LLM_GATE", "nli")
    assert build_llm_summarizer_from_env() is None
    assert "nli unavailable" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["strict", "lexcial", "on", "true"])
def test_gate_env_unknown_disables_the_layer_and_warns(monkeypatch, capsys, value):
    """A typo or `on` names SOME gate; guessing which -- or none -- is a behavior nobody chose."""
    monkeypatch.setenv(API_KEY, "sk-test")
    monkeypatch.setenv("NEUROGENESIS_LLM_GATE", value)
    assert build_llm_summarizer_from_env() is None
    assert "unknown NEUROGENESIS_LLM_GATE" in capsys.readouterr().err


def test_gate_env_is_not_resolved_when_the_layer_is_off(monkeypatch, capsys):
    """No key is the silent tests/CI default; a gate setting must not make it noisy."""
    monkeypatch.delenv(API_KEY, raising=False)
    monkeypatch.delenv(ENDPOINT, raising=False)
    monkeypatch.setenv("NEUROGENESIS_LLM_GATE", "strict")
    assert build_llm_summarizer_from_env() is None
    assert capsys.readouterr().err == ""


class _Cluster:
    def __init__(self, member_ids):
        self.member_ids = member_ids


class _Obs:
    def __init__(self, text):
        self.text = text


def test_opt_in_lexical_gate_only_emits_gated_prose():
    obs = {"a": _Obs("cache embedding results on hot paths"),
           "b": _Obs("memoize vector lookups to avoid recompute")}
    cl = _Cluster(["a", "b"])
    gate = LexicalEntailment()
    grounded = LlmSummarizer(generate=lambda p: "cache embedding results and memoize vector lookups",
                             gate=gate)
    assert grounded.summarize(cl, obs).summary != ""     # faithful fusion passes the gate
    fabricated = LlmSummarizer(generate=lambda p: "launch a rocket to the moon", gate=gate)
    assert fabricated.summarize(cl, obs).summary == ""   # ungrounded → rejected → structural fallback
    empty = LlmSummarizer(generate=lambda p: "", gate=gate)
    assert empty.summarize(cl, obs).summary == ""        # no generation → structural fallback


def test_default_is_ungated_so_faithful_prose_the_lexical_gate_vetoed_survives():
    """The imperative "Stop the kitchen timer" marks "kitchen" as negated.
    The lexical gate rejects a faithful answer that mentions it. The default
    accepts the answer and preserves the envelope's confidence."""
    obs = {"a": _Obs("Stop the kitchen timer before removing the bread from the oven."),
           "b": _Obs("The timer rings when the bread is ready.")}
    cl = _Cluster(["a", "b"])
    faithful = ("The kitchen timer rings when the bread is ready. "
                "Stop it before removing the bread from the oven.")
    reply = json.dumps({"insight": faithful, "confidence": "high"})
    assert LlmSummarizer(generate=lambda p: reply,
                         gate=LexicalEntailment()).summarize(cl, obs).summary == ""
    mem = LlmSummarizer(generate=lambda p: reply).summarize(cl, obs)
    assert (mem.summary, mem.confidence) == (faithful, "high")
    assert LlmSummarizer(generate=lambda p: "").summarize(cl, obs).summary == ""  # still needs text


@pytest.mark.parametrize("reply", [
    # an envelope attempt with an unescaped quote, fenced / pretty-printed: the first line is syntax
    '```json\n{"insight": "Use "kitchen" timer", "confidence": "high"}\n```',
    '{\n  "insight": "Use "kitchen" timer",\n  "confidence": "high"\n}',
    # a truncated envelope (finish_reason=length under NEUROGENESIS_LLM_MAX_TOKENS)
    '{"insight": "The kitchen timer rings when the bread',
    # a lead-in whose content never parsed, a reasoning tag, a label, and refusals
    "Here is the memory you asked for:\n\nThe timer rings when the bread is ready.",
    "<think>\nLet me consider the notes.",
    "Kitchen timer",
    "I'm sorry, but I can't help with that.",
    "I cannot summarize these notes.",
    "As an AI, I do not have enough context.",
    "Sorry, these notes do not share a topic.",
    "I\u2019m unable to consolidate these notes.",
])
def test_an_ungated_envelope_miss_never_stores_a_non_statement(reply):
    """The lexical gate was the envelope-miss fallback's only filter. Ungated, each of these
    replies used to become the engram's summary verbatim -- "```json", "{", a JSON fragment, the
    preamble, the refusal -- and ship as `prose_source="llm"`. Each is a miss instead, so the
    extractive summary stands, which is what the gate did with every one of them."""
    obs = {"a": _Obs("Stop the kitchen timer before removing the bread from the oven."),
           "b": _Obs("The timer rings when the bread is ready.")}
    assert LlmSummarizer(generate=lambda p: reply).summarize(_Cluster(["a", "b"]), obs).summary == ""


def test_an_ungated_envelope_miss_still_keeps_a_prose_answer():
    """The fallback exists for a model that answered in prose; that answer is still used."""
    obs = {"a": _Obs("Stop the kitchen timer before removing the bread from the oven."),
           "b": _Obs("The timer rings when the bread is ready.")}
    mem = LlmSummarizer(generate=lambda p: "The timer rings when the bread is ready.\nmore").summarize(
        _Cluster(["a", "b"]), obs)
    assert (mem.summary, mem.confidence) == ("The timer rings when the bread is ready.", "low")


def test_engram_prose_refined_behind_gate_and_digest_stable(monkeypatch):
    """run_job refines ENGRAM summaries through the LLM layer: gate-passed prose replaces the
    extractive summary (prose_source='llm'), gate-failed prose falls back to it
    (prose_source='extractive') — and in every case the snapshot/digest are byte-identical
    (prose is a post-digest display layer and never enters the persisted shape)."""
    from datetime import datetime, timedelta, timezone

    from cognition.ng_engine.application import run_job
    from cognition.ng_engine.contract import ExpNode
    from cognition.ng_engine.embedders import DeterministicEmbedder
    from cognition.ng_engine.persistence import _node_to_dict

    emb = DeterministicEmbedder(64)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    steps = ["run the database migration on the staging service",
             "build and push the container image to the registry",
             "check the service health after the rollout completes",
             "verify the migration applied to the service cleanly"]
    # A job's exp-node RECORDS carry their vectors (the snapshot's node dicts no longer do).
    nodes = [{**_node_to_dict(n), "embedding": [float(x) for x in n.embedding]}
             for n in (ExpNode(node_id=f"n{i}", text=s, timestamp=t0 + timedelta(hours=i),
                               embedding=emb.embed(s),
                               frame={"modality": "doc", "class": "semantic"})
                       for i, s in enumerate(steps))]
    job = {"prev_snapshot": None, "exp_nodes": nodes, "activations": [],
           "t_now": (t0 + timedelta(days=1)).isoformat().replace("+00:00", "Z"),
           "cfg": {"k": 3, "kmax": 8, "min_membrane_size": 2}}

    monkeypatch.delenv(ENDPOINT, raising=False)
    monkeypatch.delenv(API_KEY, raising=False)
    off = run_job(job)
    assert off["engrams"], "corpus formed no engram — the assertions below would be vacuous"
    assert all(e["prose_source"] == "" for e in off["engrams"])   # layer off ⇒ untouched

    grounded = LlmSummarizer(
        generate=lambda p: "run the database migration and verify it applied to the service")
    monkeypatch.setattr("cognition.ng_engine.llm.build_llm_summarizer_from_env",
                        lambda **_: grounded)
    on = run_job(job)
    assert on["digest"] == off["digest"]                          # prose never enters the digest
    assert on["snapshot"] == off["snapshot"]
    assert all(e["prose_source"] == "llm" for e in on["engrams"])
    assert all("prose_source" not in d                            # ...nor the snapshot shape
               for d in on["snapshot"]["ledger"]["engrams"].values())

    def fabricated_with(on_failure=None):
        return LlmSummarizer(generate=lambda p: "launch a rocket to the moon",
                             gate=LexicalEntailment(),             # the opt-in gate rejects
                             on_failure=on_failure)
    monkeypatch.setattr("cognition.ng_engine.llm.build_llm_summarizer_from_env", fabricated_with)
    fb = run_job(job)
    assert fb["digest"] == off["digest"]
    assert all(e["prose_source"] == "extractive" for e in fb["engrams"])
    by_id = {e["engram_id"]: e["summary"] for e in off["engrams"]}
    assert all(e["summary"] == by_id[e["engram_id"]] for e in fb["engrams"])  # fallback keeps it

    # The failure diagnostics observe the pass and change nothing in it, even when the
    # hook itself raises: same digest, same snapshot, same extractive prose.
    def raising(code):
        raise RuntimeError("a broken diagnostic sink")
    monkeypatch.setattr("cognition.ng_engine.llm.build_llm_summarizer_from_env",
                        lambda **_: fabricated_with(raising))
    broken = run_job(job)
    assert (broken["digest"], broken["snapshot"]) == (fb["digest"], fb["snapshot"])
    assert [(e["summary"], e["prose_source"]) for e in broken["engrams"]] == \
           [(e["summary"], e["prose_source"]) for e in fb["engrams"]]
