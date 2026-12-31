"""Validate decision request shapes, retries and consent with synthetic responses."""
from __future__ import annotations

import copy
import io
import json

import pytest

from cognition.llm_transport import (SYSTEMONE_ROUTES, SystemOneClient, TransportError,
                                     parse_response, systemone_url, validate_questions)
from cognition.llm_transport.consent import PLATFORM_ENV, ConsentError

STATE = "The hikers finished the lower trail. They will probably try the ridge tomorrow."

QUESTIONS = {
    "has_commitment": {"type": "noul",
                       "instructions": "Does this text state an intent, plan or commitment to do "
                                       "something later?"},
    "certainty": {"type": "choice", "instructions": "How certain is the main claim of this text?",
                  "criteria": {"verified": "confirmed by an observed result",
                               "asserted": "stated as fact without evidence",
                               "hedged": "qualified with may/probably/likely",
                               "speculative": "a guess or hypothesis",
                               "negated": "stated as not true"}},
    "severity": {"type": "score", "instructions": "How severe is the problem described?",
                 "criteria": ["none", "minor", "major"]},
}

SAMPLE = {
    "model": "example-model",
    "answers": {
        "certainty": {"choice": "hedged", "confidence": 0.8,
                      "probabilities": {"asserted": 0.05, "hedged": 0.8, "negated": 0.01,
                                        "speculative": 0.04, "verified": 0.1},
                      "type": "choice"},
        "has_commitment": {"noul": 0.995, "type": "noul"},
        "severity": {"confidence": 0.6, "legend": {"0": "none", "1": "minor", "2": "major"},
                     "probabilities": {"0": 0.25, "1": 0.6, "2": 0.15},
                     "score": 0.9, "type": "score"},
    },
    "usage": {"input_tokens": 100, "output_tokens": 3},
}

FOUNDRY = "https://sample.cognitiveservices.azure.com/"


class _Transport:
    """A stand-in for `post_json` that records each call and replays scripted outcomes."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes) or [SAMPLE]
        self.calls = []

    def __call__(self, url, body, headers, timeout, **kwargs):
        self.calls.append({"url": url, "body": body, "headers": headers, "timeout": timeout, **kwargs})
        outcome = self.outcomes[min(len(self.calls), len(self.outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return copy.deepcopy(outcome)


def _client(transport, **kwargs):
    issued = []

    def headers():
        issued.append(len(issued) + 1)
        return {"Authorization": f"Bearer tok-{len(issued)}"}

    client = SystemOneClient.for_endpoint(FOUNDRY, "decision-1", headers, transport=transport,
                                          sleep=lambda _s: None, **kwargs)
    return client, issued


# ------------------------------------------------------------------ the URL and the request

def test_the_foundry_route_sits_at_the_resource_root():
    assert systemone_url(FOUNDRY) == ("https://sample.cognitiveservices.azure.com"
                                      "/providers/microsoft/v1/systemone")
    assert systemone_url("https://api.example.org", "typesafe") == "https://api.example.org/v1/systemone"
    assert set(SYSTEMONE_ROUTES) == {"foundry", "typesafe"}


def test_an_unknown_route_is_refused_rather_than_guessed():
    with pytest.raises(ValueError, match="unknown System One route"):
        systemone_url(FOUNDRY, "openai")


def test_the_request_carries_the_deployment_state_and_named_questions():
    transport = _Transport()
    client, _ = _client(transport, override_env="ANNOTATOR_ALLOW_EXTERNAL_MODEL")
    client.decide(STATE, QUESTIONS)
    call = transport.calls[0]
    assert call["body"] == {"model": "decision-1", "state": STATE, "questions": QUESTIONS}
    assert call["label"] == "systemone"
    assert call["override_env"] == "ANNOTATOR_ALLOW_EXTERNAL_MODEL"


def test_a_model_name_is_required():
    with pytest.raises(ValueError, match="needs a model"):
        SystemOneClient(FOUNDRY, "", lambda: {})


@pytest.mark.parametrize("questions, message", [
    ({}, "at least one question"),
    ({"q": {"type": "maybe", "instructions": "x"}}, "has type 'maybe'"),
    ({"q": {"type": "noul", "instructions": " "}}, "non-empty instructions"),
    ({"q": {"type": "choice", "instructions": "x", "criteria": {"only": None}}}, "2-255 criteria"),
    ({"q": {"type": "score", "instructions": "x", "criteria": ["low"]}}, "2-10 levels"),
    ({f"q{i}": {"type": "noul", "instructions": "x"} for i in range(65)}, "64-question limit"),
])
def test_a_question_set_the_protocol_rejects_never_leaves_the_process(questions, message):
    transport = _Transport()
    client, _ = _client(transport)
    with pytest.raises(ValueError, match=message):
        client.decide(STATE, questions)
    assert transport.calls == []


# ------------------------------------------------------------------ the response

def test_a_sample_response_parses_with_every_number_a_float():
    result = parse_response(SAMPLE, QUESTIONS)
    assert result.model == "example-model"
    assert (result.input_tokens, result.output_tokens) == (100, 3)
    assert result.answers["has_commitment"] == {"type": "noul", "noul": pytest.approx(0.995, abs=1e-5)}
    assert result.answers["certainty"]["choice"] == "hedged"
    assert sum(result.answers["certainty"]["probabilities"].values()) == pytest.approx(1.0)
    assert result.answers["severity"]["score"] == pytest.approx(0.9, abs=1e-3)
    assert set(result.answers["severity"]["probabilities"]) == {"0", "1", "2"}


def _mutated(edit):
    raw = copy.deepcopy(SAMPLE)
    edit(raw)
    return raw


@pytest.mark.parametrize("edit, message", [
    (lambda r: r.pop("answers"), "no answers object"),
    (lambda r: r["answers"].pop("certainty"), "answers\\['certainty'\\] is missing"),
    (lambda r: r["answers"]["has_commitment"].update(type="choice"), "has type 'choice'"),
    (lambda r: r["answers"]["has_commitment"].update(noul=1.2), "outside \\[0, 1\\]"),
    (lambda r: r["answers"]["has_commitment"].update(noul="yes"), "not a number"),
    (lambda r: r["answers"]["certainty"].update(choice="unsure"), "not one of the criteria"),
    (lambda r: r["answers"]["certainty"]["probabilities"].pop("negated"), "covers"),
    (lambda r: r["answers"]["certainty"]["probabilities"].update(hedged=0.5), "sum to"),
    (lambda r: r["answers"]["severity"].update(score=2.5), "outside the rubric"),
])
def test_a_malformed_response_is_a_non_retryable_transport_error(edit, message):
    with pytest.raises(TransportError, match=message) as caught:
        parse_response(_mutated(edit), QUESTIONS)
    assert caught.value.retryable is False


def test_missing_usage_reads_as_zero_tokens():
    result = parse_response(_mutated(lambda r: r.pop("usage")), QUESTIONS)
    assert (result.input_tokens, result.output_tokens) == (0, 0)


# ------------------------------------------------------------------ retry and auth

def test_a_throttled_call_is_retried_and_the_header_getter_is_asked_per_attempt():
    transport = _Transport(TransportError("429", status=429, retryable=True), SAMPLE)
    client, issued = _client(transport, retries=2)
    result = client.decide(STATE, QUESTIONS)
    assert result.answers["certainty"]["choice"] == "hedged"
    assert [c["headers"]["Authorization"] for c in transport.calls] == ["Bearer tok-1", "Bearer tok-2"]
    assert issued == [1, 2]


def test_a_rejected_request_is_not_retried():
    transport = _Transport(TransportError("400", status=400, retryable=False), SAMPLE)
    client, _ = _client(transport, retries=3)
    with pytest.raises(TransportError, match="400"):
        client.decide(STATE, QUESTIONS)
    assert len(transport.calls) == 1


# ------------------------------------------------------------------ consent, through the real post_json

class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_a_first_party_deployment_still_needs_an_acknowledgement(monkeypatch):
    monkeypatch.delenv(PLATFORM_ENV, raising=False)

    def unreachable(*_a, **_kw):
        raise AssertionError("the request reached the network without consent")

    monkeypatch.setattr("cognition.llm_transport.transport._open_request", unreachable)
    client = SystemOneClient.for_endpoint(FOUNDRY, "decision-1", lambda: {},
                                          override_env="ANNOTATOR_ALLOW_EXTERNAL_MODEL")
    with pytest.raises(ConsentError):
        client.decide(STATE, QUESTIONS)


def test_the_annotator_override_alone_admits_the_call(monkeypatch):
    monkeypatch.delenv(PLATFORM_ENV, raising=False)
    monkeypatch.setenv("ANNOTATOR_ALLOW_EXTERNAL_MODEL", "on")
    monkeypatch.setattr("cognition.llm_transport.transport._open_request",
                        lambda *_a, **_kw: _Resp(json.dumps(SAMPLE).encode()))
    client = SystemOneClient.for_endpoint(FOUNDRY, "decision-1", lambda: {},
                                          override_env="ANNOTATOR_ALLOW_EXTERNAL_MODEL")
    assert client.decide(STATE, QUESTIONS).answers["has_commitment"]["noul"] > 0.99


def test_validate_questions_accepts_the_sample_set():
    validate_questions(QUESTIONS)
