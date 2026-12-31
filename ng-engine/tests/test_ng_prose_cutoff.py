"""Offline tests for engram summary length and formatting.

Check that a compliant reply survives intact, a runaway reply is visibly
truncated and formatting errors do not silently truncate a correct answer.
"""
import json

import pytest

from cognition.ng_engine import llm as _llm
from cognition.ng_engine.llm import (PROSE_MAX_CHARS, PROSPECTIVE_MAX_CHARS,
                                     LlmSummarizer, _clip, _parse_prose_json,
                                     reset_envelope_miss_warning)


class _Obs:
    def __init__(self, oid, text, timestamp="", metadata=None):
        self.observation_id, self.text = oid, text
        self.timestamp, self.metadata = timestamp, metadata or {}


class _Engram:
    def __init__(self, **kw):
        self.member_ids = kw.pop("member_ids", [])
        for k, v in kw.items():
            setattr(self, k, v)


OBS = {
    "n1": _Obs("n1", "ran pytest auth_test.py", "2026-07-16T09:00:00Z",
               {"class": "procedural", "tools": ["Bash"], "terminal_state": "failed"}),
    "n2": _Obs("n2", "pytest auth_test.py passed after the expiry fix", "2026-07-16T09:05:00Z",
               {"class": "procedural", "tools": ["Bash"], "terminal_state": "resolved"}),
}


def _summ(reply, **kw):
    return LlmSummarizer(generate=lambda p: reply, **kw)


def _mem(reply):
    return _summ(reply).summarize(_Engram(member_ids=["n1", "n2"]), OBS)


def _grounded(repeats):
    """A long candidate drawn from the OBS vocabulary, so the lexical gate passes on length."""
    return " ".join(["pytest auth_test.py passed after the expiry fix and ran"] * repeats)


# ----------------------------------------------------------------- the budget

def test_the_guard_clears_what_the_v4_prompt_authorises():
    """The cap is a runaway guard, not a length target. 120 words at ~7.4 chars/word is ~890
    characters; a guard below that cuts compliant answers, which is the bug."""
    assert PROSE_MAX_CHARS >= 120 * 7.4


def test_a_compliant_v4_answer_is_not_cut_at_the_old_600_character_cap():
    insight = _grounded(12)                      # ~700 characters, inside the v4 budget
    assert 600 < len(insight) < PROSE_MAX_CHARS
    assert _mem(json.dumps({"insight": insight, "confidence": "high"})).summary == insight


def test_an_over_budget_answer_is_cut_on_a_word_boundary_and_says_so():
    """A mid-word slice is indistinguishable from a model that simply stopped talking, which is
    how this truncation stayed invisible in the serving projection."""
    summary = _mem(json.dumps({"insight": _grounded(40), "confidence": "high"})).summary
    assert summary.endswith(" …")
    assert len(summary) <= PROSE_MAX_CHARS + 2
    assert not summary[:-2].endswith(" "), "the cut must land on a word boundary"


def test_clip_leaves_text_inside_the_limit_untouched():
    assert _clip("pytest passed.", 100) == "pytest passed."
    assert _clip("", 100) == ""


# ------------------------------------------------- the unstructured fallback

def test_an_unstructured_reply_is_no_longer_cut_at_400():
    """The envelope-miss fallback shared the undersized cap, and it is the path the local corpus
    actually took for 9 of its 41 engrams."""
    prose = _grounded(12)
    assert len(prose) > 400
    mem = _mem(prose)
    assert mem.summary == prose
    assert mem.confidence == "low", "an envelope miss stays a low-confidence answer"


def test_an_unstructured_reply_still_takes_only_the_first_line():
    """A second line of unstructured output is an ungrounded field parsed
    out of prose, and it reads as a commitment."""
    assert _mem("pytest auth_test.py passed after the expiry fix.\nnext: re-run in CI").summary \
        == "pytest auth_test.py passed after the expiry fix."


# --------------------------------------------------------- envelope tolerance

@pytest.mark.parametrize("wrapper", [
    'Here is the consolidated memory:\n{"insight": "%s", "confidence": "high"}',
    '{"insight": "%s", "confidence": "high"}\n\nLet me know if you need more detail.',
    '```json\n{"insight": "%s", "confidence": "high"}\n```',
])
def test_an_envelope_wrapped_in_commentary_is_still_read(wrapper):
    """A preamble or a sign-off is a formatting slip on a correct answer. Rejecting it dropped the
    answer to the truncated first line — which, for a preamble, is the preamble itself."""
    insight = "pytest auth_test.py passed after the expiry fix."
    mem = _mem(wrapper % insight)
    assert mem.summary == insight
    assert mem.confidence == "high", "reading the envelope recovers the self-report too"


def test_a_raw_newline_inside_the_json_string_is_tolerated():
    """Invalid JSON, but it does not change what the model said."""
    mem = _mem('{"insight": "pytest auth_test.py passed\nafter the expiry fix.",'
               ' "confidence": "medium"}')
    assert "after the expiry fix" in mem.summary
    assert mem.confidence == "medium"


def test_genuinely_unstructured_output_is_still_a_miss():
    """Tolerance has a floor: no braces, no envelope. The fallback must still be reachable."""
    assert _parse_prose_json("pytest auth_test.py passed after the expiry fix.") is None
    assert _parse_prose_json('["not", "an", "object"]') is None


# ------------------------------------------ the salvage must prove it found the envelope

def test_prose_quoting_a_tool_payload_is_a_miss_not_an_empty_summary():
    """Members are agent-trajectory text, so a bare-prose reply that quotes JSON is ordinary.
    Accepting that dict as the envelope resolves `insight` to "" and the engram loses its prose
    ENTIRELY — strictly worse than the truncation this change set out to fix."""
    reply = ('The agent repeatedly saw {"error": "timeout"} when calling the auth endpoint after '
             'it ran pytest auth_test.py, and retried before the expiry fix passed.')
    assert _parse_prose_json(reply) is None, "a dict with no `insight` key is not the envelope"
    mem = _mem(reply)
    assert mem.summary == reply, "the fallback must still produce a usable insight"
    assert mem.confidence == "low"


def test_a_salvaged_object_still_has_to_carry_the_wire_key():
    assert _parse_prose_json('noise {"confidence": "high"} noise') is None
    assert _parse_prose_json('noise {"insight": "x", "confidence": "high"} noise') == {
        "insight": "x", "confidence": "high"}


def test_a_single_line_fenced_envelope_is_still_read():
    """De-fencing empties the text when the fence carries no newline, so the salvage has to scan
    the ORIGINAL reply or this shape reaches the fallback with the fence as its candidate."""
    insight = "pytest auth_test.py passed after the expiry fix."
    mem = _mem('```json {"insight": "%s", "confidence": "high"} ```' % insight)
    assert mem.summary == insight
    assert mem.confidence == "high"


# ------------------------------------------------------- the remaining raw slices

def test_prospective_is_clipped_visibly_too():
    """v2/v3 only. The same defect, one line below the fix: a cut open loop has to be
    distinguishable from a model that stopped talking."""
    loop = _grounded(20)
    assert len(loop) > PROSPECTIVE_MAX_CHARS
    mem = _summ(json.dumps({"insight": "pytest auth_test.py passed after the expiry fix.",
                            "prospective": loop, "confidence": "high"}),
                prompt_version="v3").summarize(_Engram(member_ids=["n1", "n2"]), OBS)
    assert mem.prospective.endswith(" …")
    assert len(mem.prospective) <= PROSPECTIVE_MAX_CHARS + 2


def test_the_envelope_miss_warning_re_arms_per_pass():
    """A process running multiple folds should warn once per affected pass."""
    reset_envelope_miss_warning()
    assert _llm._ENVELOPE_MISS_WARNED is False
    _mem("pytest auth_test.py passed after the expiry fix.")
    assert _llm._ENVELOPE_MISS_WARNED is True, "the first miss of a pass warns"
    _mem("pytest auth_test.py passed after the expiry fix.")
    assert _llm._ENVELOPE_MISS_WARNED is True, "and only the first"
    reset_envelope_miss_warning()
    assert _llm._ENVELOPE_MISS_WARNED is False, "the next pass re-arms it"
