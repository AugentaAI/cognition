"""The v2 engram-prose prompt: structural context in, {insight, prospective, confidence} out.

Offline — `generate` is a stub. What's pinned here is the contract around the model, not the
model: which structure reaches the prompt, how a non-conforming answer degrades, and the
per-field gating that keeps an ungrounded `prospective` from discarding a good insight.
"""
import json

import pytest

from cognition.ng_engine import prose_prompts
from cognition.ng_engine.llm import (LexicalEntailment, LlmSummarizer, _annotated_bullets,
                                     _engram_block)


class _Obs:
    def __init__(self, oid, text, timestamp="", metadata=None):
        self.observation_id, self.text = oid, text
        self.timestamp, self.metadata = timestamp, metadata or {}


class _Engram:
    """The engram shape `cli._maybe_refine_prose` passes."""
    def __init__(self, **kw):
        self.member_ids = kw.pop("member_ids", [])
        for k, v in kw.items():
            setattr(self, k, v)


class _Cluster:
    """What skills.py / agents.py pass — NONE of the engram fields. The v2 path must not
    hard-access them, or two unrelated callers break."""
    def __init__(self, member_ids):
        self.member_ids = member_ids


OBS = {
    "n1": _Obs("n1", "ran pytest auth_test.py", "2026-07-16T09:00:00Z",
               {"class": "procedural", "tools": ["Bash"], "terminal_state": "failed"}),
    "n2": _Obs("n2", "pytest auth_test.py passed after the expiry fix", "2026-07-16T09:05:00Z",
               {"class": "procedural", "tools": ["Bash"], "terminal_state": "resolved"}),
}


def _summ(reply, **kw):
    return LlmSummarizer(generate=lambda p: reply, **kw)


def _capture(reply):
    seen = {}

    def gen(prompt):
        seen["prompt"] = prompt
        return reply
    return gen, seen


# --------------------------------------------------------------------- registry

def test_v1_is_still_resolvable_after_the_v2_bump():
    """v1 remains the better prompt for a small model (it asks for less), and an engram rendered
    under it stays reproducible. Every superseded version must stay resolvable for that reason —
    the default has since moved to v3 (temporal), which is asserted in test_ng_prose_temporal."""
    assert prose_prompts.get_prose_prompt("v1") == prose_prompts.PROSE_V1
    assert prose_prompts.get_prose_prompt("v2") == prose_prompts.PROSE_V2
    assert prose_prompts.DEFAULT_PROSE_VERSION in prose_prompts.PROSE_PROMPTS


def test_unknown_version_raises():
    with pytest.raises(ValueError, match="unknown prose prompt version"):
        prose_prompts.get_prose_prompt("v9")


# --------------------------------------------------------------------- structure reaches the model

def test_the_prompt_carries_the_engines_own_analysis():
    """The v1 boundary blanked all of this and asked the model to re-derive it."""
    gen, seen = _capture(json.dumps({"insight": "In auth_test.py, pytest failed then passed "
                                                "after the expiry fix.",
                                     "prospective": None, "confidence": "high"}))
    eg = _Engram(member_ids=["n1", "n2"], core_id="n2", status="active",
                 strength=1.25, peak_strength=1.4, permeability=0.17)
    LlmSummarizer(generate=gen, current_class="procedural").summarize(eg, OBS)

    p = seen["prompt"]
    assert "class: procedural" in p and "members: 2" in p
    assert "core note: n2" in p
    assert "strength: 1.250" in p and "permeability: 0.170" in p
    # terminal_state is the field a procedural engram cannot be written without
    assert "failed" in p and "resolved" in p
    # Timestamps are trimmed to MINUTES (v3): seconds are noise in a prompt and cost tokens on
    # every one of potentially hundreds of member lines. The tool and the time both still land.
    assert "Bash" in p and "2026-07-16T09:00" in p


def test_a_detected_contradiction_is_reported_to_the_model():
    """The engine ALREADY computes this. Without it the model smooths a real disagreement into
    one confident sentence — an engram-quality bug it cannot avoid, never having been told."""
    gen, seen = _capture(json.dumps({"insight": "pytest auth_test.py was run.",
                                     "prospective": None, "confidence": "low"}))
    eg = _Engram(member_ids=["n1", "n2"], contradiction=True,
                 contradiction_reason="conflicting outcome",
                 contradiction_split=[["n1"], ["n2"]])
    LlmSummarizer(generate=gen).summarize(eg, OBS)
    assert "CONFLICT DETECTED: conflicting outcome" in seen["prompt"]
    assert "positions: n1; n2" in seen["prompt"]


def test_core_note_is_placed_first():
    bullets = _annotated_bullets([OBS["n1"], OBS["n2"]], core_id="n2")
    assert bullets.splitlines()[0].startswith("* ")
    assert "passed after the expiry fix" in bullets.splitlines()[0]


def test_engram_block_tolerates_a_bare_cluster():
    """skills.py and agents.py share this summarizer and pass a Cluster with none of these
    fields; a hard attribute access here would break both."""
    block = _engram_block(_Cluster(["n1"]), "semantic", [OBS["n1"]])
    assert "class: semantic" in block and "CONFLICT" not in block


# --------------------------------------------------------------------- parsing + gating

def test_structured_reply_populates_all_three_fields():
    """v2/v3 only — v4 removed `prospective`, so the version is pinned rather than defaulted."""
    reply = json.dumps({"insight": "In auth_test.py, pytest failed then passed after the fix.",
                        "prospective": "when the fix merges -> re-run auth_test.py in CI",
                        "confidence": "medium"})
    mem = _summ(reply, prompt_version="v3").summarize(_Engram(member_ids=["n1", "n2"]), OBS)
    assert mem.summary.startswith("In auth_test.py")
    assert mem.prospective.startswith("when the fix merges")
    assert mem.confidence == "medium"


def test_markdown_fenced_json_is_tolerated():
    """The prompt forbids fencing; models do it anyway. Refusing would discard a correct answer
    over formatting."""
    inner = json.dumps({"insight": "pytest auth_test.py passed after the expiry fix.",
                        "prospective": None, "confidence": "high"})
    mem = _summ(f"```json\n{inner}\n```").summarize(_Engram(member_ids=["n1", "n2"]), OBS)
    assert mem.summary.startswith("pytest auth_test.py passed")
    assert mem.prospective == ""


def test_an_unparseable_confidence_becomes_low():
    reply = json.dumps({"insight": "pytest auth_test.py passed after the expiry fix.",
                        "prospective": None, "confidence": "very sure"})
    assert _summ(reply).summarize(_Engram(member_ids=["n1", "n2"]), OBS).confidence == "low"


def test_prose_reply_degrades_to_the_first_line_and_never_salvages_prospective():
    """A model that ignored the envelope still gets its insight used — but an ungrounded field
    parsed out of unstructured prose is a guess about a guess, and this one reads as a
    commitment."""
    mem = _summ("pytest auth_test.py passed after the expiry fix.\nnext: re-run in CI") \
        .summarize(_Engram(member_ids=["n1", "n2"]), OBS)
    assert mem.summary == "pytest auth_test.py passed after the expiry fix."
    assert mem.prospective == ""
    assert mem.confidence == "low"


def test_an_ungrounded_prospective_does_not_sink_a_grounded_insight():
    """The point of per-field gating. `prospective` is ungrounded BY CONSTRUCTION — it states what
    has not happened — so gating the pair together would discard good insights forever."""
    reply = json.dumps({
        "insight": "pytest auth_test.py passed after the expiry fix.",
        "prospective": "when the library opens -> return the borrowed books",
        "confidence": "high"})
    mem = _summ(reply, prompt_version="v3").summarize(_Engram(member_ids=["n1", "n2"]), OBS)
    assert mem.summary                      # survived
    assert "borrowed books" in mem.prospective   # rode along, ungated, as a suggestion


def test_a_fabricated_insight_is_still_rejected_and_takes_the_rest_with_it():
    """Under an opt-in gate (off by default): when it rejects, nothing is emitted —
    the extractive summary stands, and companions to a discarded insight must not survive it."""
    reply = json.dumps({"insight": "launch a rocket to the moon", "prospective": "x -> y",
                        "confidence": "high"})
    mem = _summ(reply, gate=LexicalEntailment()).summarize(_Engram(member_ids=["n1", "n2"]), OBS)
    assert mem.summary == "" and mem.prospective == "" and mem.confidence == ""


def test_member_cap_is_no_longer_sized_for_a_3b_model():
    """v1 capped at 12 for a 3B window. The cap is now OFF by default — an engram is a
    consolidation of its members, so summarizing a truncated subset answers a different question.
    `max_members=60` remains available; see test_ng_prose_member_cap.py for the cap's own
    behaviour (core-first truncation, the env override, and `N of M shown`)."""
    obs = {f"n{i}": _Obs(f"n{i}", f"note number {i}") for i in range(80)}
    gen, seen = _capture(json.dumps({"insight": "notes were recorded.", "prospective": None,
                                     "confidence": "low"}))
    LlmSummarizer(generate=gen).summarize(_Engram(member_ids=list(obs)), obs)
    assert seen["prompt"].count("note number ") == 80      # ALL of them, not 60 and not v1's 12


# --------------------------------------------------------------------- v4 dropped `prospective`

def test_v4_is_the_default_and_never_populates_prospective():
    """v4 removed the field. A model still answering v3's shape must NOT have it smuggled back:
    the two are grounded differently — the statement is attested against member text, an open loop
    states what has not happened and cannot be attested at all — and putting them side by side
    asked every reader to hold that distinction with nothing in the format explaining it."""
    from cognition.ng_engine import prose_prompts
    assert prose_prompts.DEFAULT_PROSE_VERSION == "v4"
    reply = json.dumps({"insight": "pytest auth_test.py passed after the expiry fix.",
                        "prospective": "when the fix merges -> re-run auth_test.py in CI",
                        "confidence": "high"})
    mem = _summ(reply).summarize(_Engram(member_ids=["n1", "n2"]), OBS)
    assert mem.summary.startswith("pytest auth_test.py")
    assert mem.prospective == "", "v4 must not carry an open loop, even when the model sends one"
    assert mem.confidence == "high"


def test_v4_asks_for_no_prospective_and_gives_the_statement_more_room():
    from cognition.ng_engine.prose_prompts import get_prose_prompt
    v3, v4 = get_prose_prompt("v3"), get_prose_prompt("v4")
    assert "## PROSPECTIVE" in v3 and "## PROSPECTIVE" not in v4
    # The JSON ENVELOPE key, not the bare word: v4 still names `prospective` in the class list and
    # in the do-not-use-these-words rule, and both are correct.
    assert '"prospective": "<' in v3 and '"prospective": "<' not in v4
    assert "fewer than 60 words" in v3 and "fewer than 120 words" in v4
    # the temporal contract must survive the trim
    assert "## TIME" in v4 and 'Never describe time relative to "now"' in v4


def test_older_versions_keep_their_open_loop():
    """v2/v3 stay resolvable so an engram rendered under them reproduces exactly."""
    reply = json.dumps({"insight": "pytest auth_test.py passed after the expiry fix.",
                        "prospective": "when the fix merges -> re-run auth_test.py in CI",
                        "confidence": "high"})
    for v in ("v2", "v3"):
        mem = _summ(reply, prompt_version=v).summarize(_Engram(member_ids=["n1", "n2"]), OBS)
        assert mem.prospective.startswith("when the fix merges"), v
