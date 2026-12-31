"""Why a prose request ended extractive: one bounded code per failure, through an
injected hook, never touching the prose itself.

The HTTP adapter is stubbed. Neither the prompt, the answer nor the provider's
message may reach a code or tally.
"""
import json
import socket
import urllib.error

import pytest

from cognition.llm_transport import TransportError
from cognition.ng_engine import llm
from cognition.ng_engine.application import ProseWork, prepare_prose
from cognition.ng_engine.llm import (PROSE_FAILURE_STAGES, LexicalEntailment, LlmSummarizer,
                                     ProseFailures, build_llm, build_llm_summarizer_from_env,
                                     prose_failure_stage)

PRIVATE = "PRIVATE tenant text the provider echoed back"


@pytest.fixture
def llm_env(monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("NEUROGENESIS_LLM_RETRIES", "0")       # no backoff sleeps between attempts
    for var in ("NEUROGENESIS_LLM_ENDPOINT", "NEUROGENESIS_LLM_MODEL", "NEUROGENESIS_LLM_TIMEOUT",
                "NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS", "NEUROGENESIS_LLM_GATE"):
        monkeypatch.delenv(var, raising=False)


def answer(monkeypatch, response):
    def fake_post(url, body, headers, timeout):
        if isinstance(response, BaseException):
            raise response
        return response
    monkeypatch.setattr(llm, "_http_post_json", fake_post)


def transport_error(cause, **options):
    """What `llm_transport.post_json` raises: a `TransportError` chained to the urllib failure."""
    try:
        raise cause
    except BaseException as original:
        try:
            raise TransportError(f"chat/completions call failed: {PRIVATE}", **options) from original
        except TransportError as wrapped:
            return wrapped


@pytest.mark.parametrize("response,code", [
    (transport_error(urllib.error.URLError("refused"), retryable=True), "provider_transport"),
    (transport_error(urllib.error.URLError(socket.timeout("timed out")), retryable=True), "timeout"),
    (transport_error(TimeoutError("read timed out"), retryable=True), "timeout"),
    (transport_error(ValueError("Expecting value"), retryable=False), "malformed_response"),
    (transport_error(OSError("x"), status=429, retryable=True, provider_message=PRIVATE),
     "provider_http_429"),
    (transport_error(OSError("x"), status=400, provider_message=PRIVATE), "provider_http_400"),
    ({"choices": []}, "malformed_response"),
    ({"choices": [{"message": {}}]}, "malformed_response"),
    ({"choices": [{"message": {"content": ["not", "text"]}}]}, "malformed_response"),
    ({"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}, "output_token_ceiling"),
    ({"choices": [{"message": {"content": None}, "finish_reason": "stop"}]}, "provider_incomplete"),
])
def test_each_request_failure_is_named_once(llm_env, monkeypatch, response, code):
    answer(monkeypatch, response)
    seen = []
    generate = build_llm(on_failure=seen.append)
    assert generate("summarize these notes") == ""            # unchanged: still extractive
    assert seen == [code]
    assert prose_failure_stage(code) == "synthesis"


def test_a_spent_budget_names_every_request_it_skips(llm_env, monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS", "10")
    clock = type("Clock", (), {"now": 0.0, "monotonic": lambda self: self.now})()
    monkeypatch.setattr(llm, "time", clock)
    answer(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    seen = []
    generate = build_llm_summarizer_from_env(on_failure=seen.append).generate
    assert generate("p") == "x"
    clock.now += 11
    assert generate("p") == "" and generate("p") == ""
    assert seen == ["timeout", "timeout"]


def test_a_successful_request_reports_nothing(llm_env, monkeypatch):
    answer(monkeypatch, {"choices": [{"message": {"content": "a statement"}, "finish_reason": "stop"}]})
    seen = []
    assert build_llm(on_failure=seen.append)("p") == "a statement"
    assert seen == []


class _Obs:
    def __init__(self, text):
        self.text, self.timestamp, self.observation_id, self.metadata = text, "", "", {}


class _Cluster:
    def __init__(self, ids):
        self.member_ids, self.core_id, self.status = ids, ids[0], "living"
        self.heat = self.strength = self.permeability = 1.0
        self.contradiction, self.contradiction_reason = False, ""


@pytest.mark.parametrize("raw,gate,code", [
    ("", None, None),                                    # a failed request: already named by it
    ('{"insight": "The timer rings when the bread is ready.", "confidence": "high"}', None, None),
    ("The timer rings when the bread is ready.\nmore", None, None),   # salvaged from a missed envelope
    ("{}", None, "validation_rejected"),                  # an envelope with no insight
    ('{"insight": ""}', None, "validation_rejected"),
    ("```\n\n```", None, "no_json_object"),               # nothing to parse, nothing to salvage
    ('{"insight": "launch a rocket to the moon"}', LexicalEntailment(), "validation_rejected"),
])
def test_an_unusable_answer_is_named_once(raw, gate, code):
    seen = []
    summ = LlmSummarizer(generate=lambda p: raw, gate=gate, on_failure=seen.append)
    obs = {"a": _Obs("Stop the kitchen timer before removing the bread from the oven."),
           "b": _Obs("The timer rings when the bread is ready.")}
    summ.summarize(_Cluster(["a", "b"]), obs)
    assert seen == ([] if code is None else [code])
    if code is not None:
        assert prose_failure_stage(code) in ("parse", "validation")


def test_a_hook_that_raises_changes_nothing(llm_env, monkeypatch):
    def broken(code):
        raise RuntimeError(PRIVATE)
    answer(monkeypatch, transport_error(urllib.error.URLError("refused"), retryable=True))
    assert build_llm(on_failure=broken)("p") == ""
    summ = LlmSummarizer(generate=lambda p: "{}", on_failure=broken)
    assert summ.interpret("{}", ["a note"]).summary == ""


def test_prose_failure_codes_and_stages():
    """Only the documented failure codes and HTTP errors have a stage."""
    assert PROSE_FAILURE_STAGES == {
        "provider_transport": "synthesis",
        "timeout": "synthesis",
        "malformed_response": "synthesis",
        "output_token_ceiling": "synthesis",
        "provider_incomplete": "synthesis",
        "no_json_object": "parse",
        "validation_rejected": "validation",
        "unclassified": "other",
    }
    for code, stage in PROSE_FAILURE_STAGES.items():
        assert prose_failure_stage(code) == stage
    assert prose_failure_stage("provider_http_503") == "synthesis"
    assert prose_failure_stage("provider_http_200") is None
    assert prose_failure_stage("PRIVATE") is None


def test_the_tally_bounds_what_it_is_given():
    failures = ProseFailures()
    for code in ("timeout", "provider_http_429", "timeout", PRIVATE):
        failures.add(code)
    assert failures.counts() == {"provider_http_429": 1, "timeout": 2, "unclassified": 1}


def test_a_pass_reports_its_failures(llm_env, monkeypatch):
    """`ProseWork.run` returns the failure counts for the current pass."""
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
    nodes = [{**_node_to_dict(n), "embedding": [float(x) for x in n.embedding]}
             for n in (ExpNode(node_id=f"n{i}", text=s, timestamp=t0 + timedelta(hours=i),
                               embedding=emb.embed(s), frame={"modality": "doc", "class": "semantic"})
                       for i, s in enumerate(steps))]
    job = {"prev_snapshot": None, "exp_nodes": nodes, "activations": [],
           "t_now": (t0 + timedelta(days=1)).isoformat().replace("+00:00", "Z"),
           "cfg": {"k": 3, "kmax": 8, "min_membrane_size": 2}}
    answer(monkeypatch, transport_error(OSError("x"), status=503, retryable=True, provider_message=PRIVATE))

    captured = {}
    real_prepare = prepare_prose

    def spy(state, cache=None, *args, **kwargs):
        work = real_prepare(state, cache, *args, **kwargs)
        assert isinstance(work, ProseWork)
        run = work.run

        def reported(*args, **kwargs):
            captured["report"] = run(*args, **kwargs)
            return captured["report"]

        work.run = reported
        captured["requested"] = work.counts()["requested"]
        return work

    monkeypatch.setattr("cognition.ng_engine.application.prepare_prose", spy)
    result = run_job(job)
    assert result["engrams"], "corpus formed no engram -- the assertions below would be vacuous"
    assert all(e["prose_source"] == "extractive" for e in result["engrams"])
    # One per engram asked, plus any skill or role prose the pass also asked for.
    counts = captured["report"]["failures"]
    assert set(counts) == {"provider_http_503"}
    assert counts["provider_http_503"] >= captured["requested"] > 0
    assert PRIVATE not in json.dumps(captured["report"])
