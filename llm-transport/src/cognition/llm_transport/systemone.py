"""Validate requests and responses for the System One decision protocol.

Each request supplies text and named questions. A noul answer gives a
probability, choice selects from labeled options, and score uses an ordered
rubric. Answers must match the requested question names, types and criteria.
Remote requests use the same consent check as chat completions."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional

from .transport import (DEFAULT_RETRIES, DEFAULT_TIMEOUT, HeaderGetter, TransportError,
                        normalize_endpoint, post_json, retrying)

#: Where the protocol sits under a resource's base URL, per host.
SYSTEMONE_ROUTES = {
    "foundry": "/providers/microsoft/v1/systemone",
    "typesafe": "/v1/systemone",
}

QUESTION_TYPES = ("noul", "choice", "score")
MAX_QUESTIONS = 64
MAX_CHOICE_OPTIONS = 255
MIN_SCORE_LEVELS, MAX_SCORE_LEVELS = 2, 10
#: Slack allowed when checking that a probability distribution sums to one.
_SUM_TOLERANCE = 1e-3


@dataclass(frozen=True)
class SystemOneResult:
    """One validated response. ``answers`` keeps the provider's own shape per question type,
    with every number coerced to ``float``."""

    model: str
    answers: Mapping[str, Mapping[str, Any]]
    input_tokens: int
    output_tokens: int


def systemone_url(endpoint: str, route: str = "foundry") -> str:
    """The full URL for ``route`` under ``endpoint``. An unknown route raises rather than guessing
    a path, for the same reason `chat_completions_url` does."""
    try:
        path = SYSTEMONE_ROUTES[route]
    except KeyError:
        raise ValueError(f"unknown System One route {route!r}; known: {sorted(SYSTEMONE_ROUTES)}") from None
    return f"{normalize_endpoint(endpoint)}{path}"


def validate_questions(questions: Mapping[str, Mapping[str, Any]]) -> None:
    """Refuse a question set the protocol would reject, before any bytes leave the process."""
    if not isinstance(questions, Mapping) or not questions:
        raise ValueError("a System One request needs at least one question")
    if len(questions) > MAX_QUESTIONS:
        raise ValueError(f"{len(questions)} questions exceed the {MAX_QUESTIONS}-question limit")
    for name, question in questions.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"question names must be non-empty strings, got {name!r}")
        kind = question.get("type")
        if kind not in QUESTION_TYPES:
            raise ValueError(f"question {name!r} has type {kind!r}; known: {QUESTION_TYPES}")
        if not isinstance(question.get("instructions"), str) or not question["instructions"].strip():
            raise ValueError(f"question {name!r} needs non-empty instructions")
        criteria = question.get("criteria")
        if kind == "choice":
            if not isinstance(criteria, Mapping) or not 2 <= len(criteria) <= MAX_CHOICE_OPTIONS:
                raise ValueError(f"choice question {name!r} needs 2-{MAX_CHOICE_OPTIONS} criteria")
        elif kind == "score":
            if not isinstance(criteria, (list, tuple)) or not (
                    MIN_SCORE_LEVELS <= len(criteria) <= MAX_SCORE_LEVELS):
                raise ValueError(f"score question {name!r} needs "
                                 f"{MIN_SCORE_LEVELS}-{MAX_SCORE_LEVELS} levels")


def _malformed(detail: str) -> TransportError:
    return TransportError(f"systemone: malformed response: {detail}", retryable=False)


def _probability(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _malformed(f"{where} is not a number: {value!r}")
    if not 0.0 <= value <= 1.0:
        raise _malformed(f"{where} is outside [0, 1]: {value!r}")
    return float(value)


def _distribution(raw: Any, keys, where: str) -> Dict[str, float]:
    if not isinstance(raw, Mapping):
        raise _malformed(f"{where}.probabilities is not an object")
    if set(raw) != set(keys):
        raise _malformed(f"{where}.probabilities covers {sorted(raw)}, expected {sorted(keys)}")
    probs = {key: _probability(raw[key], f"{where}.probabilities[{key!r}]") for key in keys}
    if abs(sum(probs.values()) - 1.0) > _SUM_TOLERANCE:
        raise _malformed(f"{where}.probabilities sum to {sum(probs.values()):.4f}")
    return probs


def parse_response(raw: Any, questions: Mapping[str, Mapping[str, Any]]) -> SystemOneResult:
    """Validate ``raw`` against the ``questions`` that produced it."""
    if not isinstance(raw, Mapping) or not isinstance(raw.get("answers"), Mapping):
        raise _malformed("no answers object")
    answers = raw["answers"]
    parsed: Dict[str, Dict[str, Any]] = {}
    for name, question in questions.items():
        answer = answers.get(name)
        where = f"answers[{name!r}]"
        if not isinstance(answer, Mapping):
            raise _malformed(f"{where} is missing")
        kind = question["type"]
        if answer.get("type", kind) != kind:
            raise _malformed(f"{where} has type {answer.get('type')!r}, asked {kind!r}")
        if kind == "noul":
            parsed[name] = {"type": "noul", "noul": _probability(answer.get("noul"), f"{where}.noul")}
        elif kind == "choice":
            options = list(question["criteria"])
            probs = _distribution(answer.get("probabilities"), options, where)
            choice = answer.get("choice")
            if choice not in probs:
                raise _malformed(f"{where}.choice {choice!r} is not one of the criteria")
            parsed[name] = {"type": "choice", "choice": choice, "probabilities": probs,
                            "confidence": _probability(answer.get("confidence"),
                                                       f"{where}.confidence")}
        else:
            levels = [str(i) for i in range(len(question["criteria"]))]
            probs = _distribution(answer.get("probabilities"), levels, where)
            score = answer.get("score")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not (
                    0.0 <= score <= len(levels) - 1):
                raise _malformed(f"{where}.score {score!r} is outside the rubric")
            parsed[name] = {"type": "score", "score": float(score), "probabilities": probs,
                            "confidence": _probability(answer.get("confidence"),
                                                       f"{where}.confidence")}
    usage = raw.get("usage") if isinstance(raw.get("usage"), Mapping) else {}
    return SystemOneResult(model=str(raw.get("model") or ""), answers=parsed,
                           input_tokens=int(usage.get("input_tokens") or 0),
                           output_tokens=int(usage.get("output_tokens") or 0))


class SystemOneClient:
    """Ask one decision model typed questions about a text.

    ``headers`` is a getter asked once per attempt (see `auth_header_getter`), so an Entra token
    refreshes on its own across a long backfill. ``transport`` and ``sleep`` are seams for tests.
    """

    def __init__(self, url: str, model: str, headers: HeaderGetter, *,
                 timeout: Optional[float] = DEFAULT_TIMEOUT, retries: int = DEFAULT_RETRIES,
                 label: str = "systemone", override_env: Optional[str] = None,
                 transport: Callable[..., dict] = post_json, sleep=time.sleep, warn=None) -> None:
        if not model:
            raise ValueError("a System One client needs a model (the deployment name on Foundry)")
        self.url = url
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.label = label
        self.override_env = override_env
        self._headers = headers
        self._transport = transport
        self._sleep = sleep
        self._warn = warn

    @classmethod
    def for_endpoint(cls, endpoint: str, model: str, headers: HeaderGetter, *,
                     route: str = "foundry", **kwargs: Any) -> "SystemOneClient":
        return cls(systemone_url(endpoint, route), model, headers, **kwargs)

    def decide(self, state: Any, questions: Mapping[str, Mapping[str, Any]]) -> SystemOneResult:
        """One request, retried per the client's policy, validated against ``questions``."""
        validate_questions(questions)
        body = {"model": self.model, "state": state, "questions": dict(questions)}

        def call() -> dict:
            return self._transport(self.url, body, self._headers(), self.timeout,
                                   label=self.label, override_env=self.override_env)

        raw = retrying(call, retries=self.retries, sleep=self._sleep, warn=self._warn,
                       label=self.label)
        return parse_response(raw, questions)
