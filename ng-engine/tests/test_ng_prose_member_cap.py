"""The engram-prose member cap: OFF by default, available when it is the right trade.

An engram IS a consolidation of its members. Summarizing a truncated subset therefore answers a
different question than the one asked — and answers it with no indication that it did. v1 capped at
12 for a 3B context window and v2 raised it to 60, which meant a real 85-member engram was
synthesized from 14% of itself and read exactly like one synthesized from all of it. That is the
argument for the default; the cap itself stays, because a small-context model or a hard cost
ceiling on a sweep are real constraints.
"""
from __future__ import annotations

import json

import pytest

from cognition.ng_engine.llm import LlmSummarizer, build_llm_summarizer_from_env


class _Obs:
    def __init__(self, oid, text, ts=""):
        self.observation_id = oid
        self.text = text
        self.timestamp = ts
        self.metadata = {}


class _Cluster:
    def __init__(self, member_ids, core_id=""):
        self.member_ids = member_ids
        self.core_id = core_id


def _summarizer(**kw):
    seen = {}

    def gen(prompt):
        seen["prompt"] = prompt
        return json.dumps({"insight": "notes were recorded about the work.",
                           "prospective": None, "confidence": "low"})

    return LlmSummarizer(generate=gen, **kw), seen


def _corpus(n):
    return {f"n{i}": _Obs(f"n{i}", f"note number {i}", f"2026-07-09T08:{i:02d}") for i in range(n)}


def test_no_cap_by_default():
    summ, _ = _summarizer()
    assert summ.max_members is None


def test_every_member_reaches_the_prompt_by_default():
    """The regression that matters: 80 members in, 80 members rendered."""
    summ, seen = _summarizer()
    obs = _corpus(80)
    summ.summarize(_Cluster(list(obs), core_id="n0"), obs)
    for i in (0, 12, 60, 79):     # 12 and 60 are the two historical caps
        assert f"note number {i}" in seen["prompt"], f"member {i} was dropped"
    assert seen["prompt"].count("note number ") == 80


def test_a_cap_still_truncates_when_asked_for():
    summ, seen = _summarizer(max_members=3)
    obs = _corpus(20)
    summ.summarize(_Cluster(list(obs), core_id="n0"), obs)
    assert seen["prompt"].count("note number ") == 3


def test_a_cap_never_discards_the_core_note():
    """The previous slice took `member_ids` order, so a cap could drop the core note — the one
    member the prompt explicitly tells the model to weight most. Core-first now precedes the
    truncation, so the surviving subset always contains the centre."""
    summ, seen = _summarizer(max_members=2)
    obs = _corpus(20)
    # core is LAST in both id order and timestamp order: the worst case for a naive slice.
    summ.summarize(_Cluster(list(obs), core_id="n19"), obs)
    assert "note number 19" in seen["prompt"]
    assert seen["prompt"].count("note number ") == 2


def test_a_capped_prompt_still_describes_the_WHOLE_engram():
    """The ENGRAM block is the ENGINE's analysis, so every attribute in it has to be the engram's
    own. `born` and `reinforced` always were; the count and the span were derived from the truncated
    list, which — because core-first ordering then sorts by timestamp — reported a span biased
    early and narrower than the truth, with nothing saying so. Now the block says `N of M shown`
    and spans all M."""
    summ, seen = _summarizer(max_members=3)
    obs = _corpus(20)                       # stamps run 08:00 .. 08:19
    summ.summarize(_Cluster(list(obs), core_id="n0"), obs)
    assert "members: 3 of 20 shown" in seen["prompt"]
    assert "member span: 2026-07-09T08:00 -> 2026-07-09T08:19" in seen["prompt"]
    assert seen["prompt"].count("note number ") == 3      # the BULLETS are still truncated


def test_an_uncapped_prompt_reports_a_plain_count():
    """No cap, nothing withheld — `N of N shown` would imply a subset that does not exist."""
    summ, seen = _summarizer()
    obs = _corpus(5)
    summ.summarize(_Cluster(list(obs), core_id="n0"), obs)
    assert "members: 5" in seen["prompt"] and "shown" not in seen["prompt"]


def test_a_cap_larger_than_the_engram_is_a_no_op():
    summ, seen = _summarizer(max_members=500)
    obs = _corpus(5)
    summ.summarize(_Cluster(list(obs), core_id="n0"), obs)
    assert seen["prompt"].count("note number ") == 5


def test_an_empty_engram_still_returns_empty_rather_than_calling_out():
    summ, seen = _summarizer()
    assert summ.summarize(_Cluster([]), {}).summary == ""
    assert "prompt" not in seen        # no member, no metered call


@pytest.mark.parametrize("bad", ["", "0", "-5", "not-a-number", "  "])
def test_the_env_override_treats_nonsense_as_no_cap(monkeypatch, bad):
    """Unset/blank/0/negative all mean NO CAP. A `${VAR:-}` pass-through must not be able to
    truncate an engram to nothing, and a typo must not silently shrink one."""
    monkeypatch.setenv("NEUROGENESIS_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("NEUROGENESIS_LLM_PROSE_MAX_MEMBERS", bad)
    assert build_llm_summarizer_from_env().max_members is None


def test_the_env_override_accepts_a_positive_integer(monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("NEUROGENESIS_LLM_PROSE_MAX_MEMBERS", "60")
    assert build_llm_summarizer_from_env().max_members == 60


def test_an_unset_override_is_no_cap(monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_API_KEY", "sk-test")
    monkeypatch.delenv("NEUROGENESIS_LLM_PROSE_MAX_MEMBERS", raising=False)
    assert build_llm_summarizer_from_env().max_members is None
