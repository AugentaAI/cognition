"""The decision-model question set for one claim.

One decision model request per claim asks, in a single call:

- ``has_<type>``: yes/no, does the claim express this type at all;
- ``kind_<type>``: which sub-label, if it does;
- ``cand_<i>``: for each cue span, which type (or ``none``) that phrase expresses.

Certainty is always present, so it only needs a sub-label. Option order
is shuffled deterministically using the claim text as a seed. Answers
are keyed by option name.
"""
from __future__ import annotations

import hashlib
import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .cues import Candidate
from .types import MODEL_TYPES

QUESTIONS_VERSION = "model-v1"

#: Types every claim has; only their kind is asked.
ALWAYS_PRESENT = ("certainty",)

#: What each type means, as the model is told.
DEFINITIONS: Mapping[str, str] = {
    "action": ("something a person, agent or system did, or an event that happened (built, "
               "changed, ran, investigated, deployed, fixed, decided, reported, broke); not a "
               "description of how something works or what it is"),
    "state": "the state or status of something (failing, passing, blocked, enabled, healthy...)",
    "intent": "an intent, plan, request or commitment to do something later",
    "constraint": "a rule, requirement, prohibition, condition or limit",
    "causal": "a cause, a reason, a purpose or a consequence",
    "certainty": "how certain the claim's main statement is",
}

#: The ``false`` side of each ``has_`` question, where "no" needs saying precisely.
_ABSENT = {
    "action": ("no: the claim only describes how something works, what something is, or a rule, "
               "and nobody did anything"),
}

SUBLABELS: Mapping[str, Mapping[str, str]] = {
    "action": {
        "build": "created or implemented something new",
        "change": "modified, configured, upgraded or renamed something",
        "remove": "deleted, dropped, reverted or retired something",
        "run": "ran, tested, measured or executed something",
        "investigate": "read, searched, reviewed or diagnosed something",
        "deploy": "deployed, released, merged or shipped something",
        "fix": "fixed or repaired a problem",
        "decide": "made or recorded a decision",
        "communicate": "asked, told, reported or filed something",
        "incident": "an outage, failure, regression or incident happened",
    },
    "state": {
        "failed": "failed, broken, erroring or down",
        "succeeded": "passed, succeeded, working or healthy",
        "in_progress": "running, pending or in progress",
        "blocked": "blocked, stuck or waiting on something",
        "enabled": "turned on, enabled or live",
        "disabled": "turned off, disabled, deprecated or retired",
    },
    "intent": {
        "commitment": "a promise or decision to do something",
        "plan": "a plan or intended next step",
        "request": "someone asked for something to be done",
        "suggestion": "a proposal or suggestion, not yet agreed",
    },
    "constraint": {
        "requirement": "something must or should be done, or is needed",
        "prohibition": "something must not or should never be done",
        "condition": "something applies only when, if or unless a condition holds",
        "limit": "a numeric bound: a cap, quota, timeout, threshold or maximum",
    },
    "causal": {
        "cause": "states why something happened",
        "purpose": "states what something is for",
        "consequence": "states what something led to",
    },
    "certainty": {
        "verified": ("the claim reports a check that was performed and its result: a test that "
                     "passed or failed, a run, a measurement, or something confirmed"),
        "asserted": ("stated as fact with no check reported in the claim, including "
                     "descriptions, documentation and figures quoted from elsewhere"),
        "hedged": "qualified with may, probably, likely, about, seems or appears",
        "speculative": "a guess or hypothesis",
        "negated": "the main statement is that something is not the case or did not happen",
    },
}

NONE_OPTION = "none"


def _rng(text: str) -> random.Random:
    return random.Random(int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16))


def _shuffled(options: Mapping[str, Optional[str]], rng: random.Random) -> Dict[str, Optional[str]]:
    items = list(options.items())
    rng.shuffle(items)
    return dict(items)


def state_text(claim: str, excerpt: Optional[str] = None) -> str:
    """The ``state`` the model reads: the claim, and the cited source excerpt when one is given."""
    if not excerpt:
        return claim
    return f"CLAIM: {claim}\n\nSOURCE EXCERPT (what the claim was written from):\n{excerpt}"


def build(claim: str, cands: Sequence[Candidate]) -> Dict[str, Dict]:
    """The question map for ``claim`` and its cue ``cands``. Deterministic for a given input."""
    rng = _rng(claim)
    questions: Dict[str, Dict] = {}
    for t in MODEL_TYPES:
        if t in ALWAYS_PRESENT:
            questions[f"kind_{t}"] = {
                "type": "choice",
                "instructions": f"Which best describes {DEFINITIONS[t]}?",
                "criteria": _shuffled(SUBLABELS[t], rng),
            }
            continue
        questions[f"has_{t}"] = {
            "type": "noul",
            "instructions": f"Does the claim express {DEFINITIONS[t]}?",
            "criteria": {"true": f"yes: the claim contains {DEFINITIONS[t]}",
                         "false": _ABSENT.get(t, f"no: the claim contains no {t}")},
        }
        questions[f"kind_{t}"] = {
            "type": "choice",
            "instructions": f"If the claim expresses {DEFINITIONS[t]}, which kind is it?",
            "criteria": _shuffled(SUBLABELS[t], rng),
        }
    type_options = {t: DEFINITIONS[t] for t in MODEL_TYPES}
    type_options[NONE_OPTION] = "none of these; the phrase is ordinary wording"
    for i, cand in enumerate(cands):
        questions[f"cand_{i}"] = {
            "type": "choice",
            "instructions": (f'In the claim, what does the phrase "{cand.raw}" (characters '
                             f"{cand.start}-{cand.end}) express?"),
            "criteria": _shuffled(type_options, rng),
        }
    return questions


def candidate_index(question_name: str) -> Optional[int]:
    """``cand_3`` -> 3; anything else -> None."""
    if question_name.startswith("cand_") and question_name[5:].isdigit():
        return int(question_name[5:])
    return None


def type_questions() -> List[Tuple[str, Optional[str], str]]:
    """``(type, has_question, kind_question)`` for every model type, in `MODEL_TYPES` order.
    ``has_question`` is ``None`` for a type in `ALWAYS_PRESENT`."""
    return [(t, None if t in ALWAYS_PRESENT else f"has_{t}", f"kind_{t}") for t in MODEL_TYPES]
