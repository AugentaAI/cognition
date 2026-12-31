"""The engram-prose prompt's TEMPORAL surface, and the member cap that is no longer a default.

v2 handed the model a column of raw ISO stamps and then asked `episodic` to "state what happened in
chronological order, using the timestamps" and `prospective` to find unresolved threads. Both are
temporal judgements, and the model had to do date arithmetic across every member line to make them
— while NG already knew the birth, the span, and the reinforcement count and threw all of it away.
These tests pin what reaches the prompt. The member cap lives in `test_ng_prose_member_cap.py`.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from cognition.ng_engine.llm import (_annotated_bullets, _engram_block, _fmt_span, _iso_min,
                                     _parse_iso, _temporal_lines)
from cognition.ng_engine.prose_prompts import (DEFAULT_PROSE_VERSION, PROSE_PROMPTS,
                                               get_prose_prompt)

BASE = datetime(2026, 7, 9, 8, 32)


class _Obs:
    def __init__(self, oid, text, ts, meta=None):
        self.observation_id = oid
        self.text = text
        self.timestamp = ts
        self.metadata = meta or {}


class _Engram:
    engram_id = "e001"
    memory_class = "procedural"
    status = "active"
    core_id = "n2"
    born_t = BASE
    strength = 12.5
    peak_strength = 12.5
    permeability = 0.213
    contradiction = False
    strength_history = [("2026-07-09T08:32:00", 1.0), ("2026-07-15T10:00:00", 8.2),
                        ("2026-07-21T16:26:00", 12.5)]
    member_ids = ["n1", "n2", "n3"]


def _members():
    return [
        _Obs("n1", "pytest auth_test.py failed: AssertionError", BASE,
             {"class": "procedural", "tools": ["Bash"]}),
        _Obs("n2", "the agent fixed the expiry unit", BASE + timedelta(minutes=4),
             {"class": "procedural", "terminal_state": "resolved"}),
        _Obs("n3", "verified the suite passes", BASE + timedelta(days=6, hours=2),
             {"class": "episodic"}),
    ]


# --------------------------------------------------------------------------- duration formatting

@pytest.mark.parametrize("seconds,expected", [
    (0, "0m"),          # the earliest note's own offset — "<1m" would read as "after itself"
    (30, "<1m"),
    (240, "4m"),
    (3600, "1h"),
    (3600 * 3 + 720, "3h 12m"),
    (86400 * 6 + 7200, "6d 2h"),
    (86400 * 12, "12d"),
    (-5, "0m"),         # never emit a negative duration
])
def test_fmt_span(seconds, expected):
    assert _fmt_span(seconds) == expected


def test_iso_is_trimmed_to_minutes():
    """Seconds are noise in a prompt and cost tokens on every one of hundreds of member lines."""
    assert _iso_min(datetime(2026, 7, 9, 8, 32, 45, 123)) == "2026-07-09T08:32"
    assert _iso_min("") == ""


def test_an_aware_stamp_keeps_its_frame_by_normalizing_to_utc():
    """Trimming to 16 chars used to DROP the offset, so `13:00+04:00` and `09:00+00:00` -- the same
    instant -- rendered four hours apart, next to elapsed offsets computed from the real datetimes.
    One frame for every rendered stamp, or the column and the offsets beside it disagree."""
    from datetime import timezone as _tz
    same_instant = [
        datetime(2026, 7, 9, 13, 0, tzinfo=_tz(timedelta(hours=4))),
        datetime(2026, 7, 9, 9, 0, tzinfo=_tz.utc),
    ]
    assert {_iso_min(t) for t in same_instant} == {"2026-07-09T09:00Z"}
    # A naive stamp has no offset to normalize and is rendered as-is -- and is NOT marked Z, so a
    # mixed corpus never presents the two as interchangeable.
    assert _iso_min(datetime(2026, 7, 9, 9, 0)) == "2026-07-09T09:00"


def test_all_aware_stamps_at_different_offsets_render_in_one_ordering():
    """The block's stamps and its span must agree with the offsets in the bullets. Aware datetimes
    are orderable across offsets, so nothing here degrades -- it just used to render wrong."""
    from datetime import timezone as _tz
    members = [
        _Obs("n1", "first", datetime(2026, 7, 9, 13, 0, tzinfo=_tz(timedelta(hours=4)))),
        _Obs("n2", "second", datetime(2026, 7, 9, 14, 0, tzinfo=_tz.utc)),   # 5h AFTER n1
    ]
    lines = "\n".join(_temporal_lines(_Engram(), members))
    assert "member span: 2026-07-09T09:00Z -> 2026-07-09T14:00Z  (5h)" in lines
    bullets = _annotated_bullets(members, "n1")
    assert "2026-07-09T09:00Z (+0m)" in bullets
    assert "2026-07-09T14:00Z (+5h)" in bullets


def test_unparseable_timestamps_never_raise():
    """A bad stamp must cost that member its offset, not the whole prompt."""
    assert _parse_iso("not-a-date") is None
    assert _parse_iso(None) is None
    assert _parse_iso("2026-07-09T08:32:00Z") is not None      # Z is accepted


# --------------------------------------------------------------------------- the engram block

def test_the_engram_block_carries_birth_span_and_reinforcement():
    block = _engram_block(_Engram(), "procedural", _members())
    assert "born: 2026-07-09T08:32" in block
    assert "member span: 2026-07-09T08:32 -> 2026-07-15T10:32" in block
    assert "(6d 2h)" in block                                   # the duration, pre-computed
    assert "reinforced: 3x, last at 2026-07-21T16:26" in block


def test_a_single_timestamp_says_so_instead_of_claiming_a_duration():
    """A zero-length span reported as "(0m)" invites a sentence about how fast something was."""
    one = [_Obs("n1", "a", BASE), _Obs("n2", "b", BASE)]
    lines = "\n".join(_temporal_lines(_Engram(), one))
    assert "single point in time" in lines
    assert "->" not in lines


def test_temporal_lines_degrade_rather_than_raise_without_the_fields():
    """The same summarizer serves SKILLS and ROLES, which pass a plain cluster with none of this."""
    class Bare:
        member_ids = ["n1"]
    assert _temporal_lines(Bare(), [_Obs("n1", "a", "")]) == []


def test_mixed_naive_and_aware_stamps_do_not_break_the_block():
    """Real corpora mix them. Report the ends and skip the arithmetic rather than crash."""
    from datetime import timezone
    mixed = [_Obs("n1", "a", BASE), _Obs("n2", "b", BASE.replace(tzinfo=timezone.utc))]
    lines = "\n".join(_temporal_lines(_Engram(), mixed))
    assert "member span" in lines and "(6d" not in lines
    # And it says WHY the elapsed time is missing, so the model does not fill the gap itself.
    assert "mixed time zones" in lines


def test_mixed_frames_never_claim_a_single_point_in_time():
    """`single point in time` licenses the prompt to say nothing about duration. With two frames in
    play, stamps that RENDER identically can be hours apart, so asserting simultaneity there is a
    claim the data does not support -- and it used to be made."""
    from datetime import timezone as _tz
    # Naive 08:32 and aware 08:32-05:00 are FIVE HOURS apart and cannot be ordered together.
    mixed = [_Obs("n1", "a", BASE),
             _Obs("n2", "b", BASE.replace(tzinfo=_tz(timedelta(hours=-5))))]
    lines = "\n".join(_temporal_lines(_Engram(), mixed))
    assert "single point in time" not in lines
    assert "elapsed time unknown" in lines


# --------------------------------------------------------------------------- the member bullets

def test_each_note_gets_an_absolute_stamp_and_an_elapsed_offset():
    bullets = _annotated_bullets(_members(), "n2")
    assert "2026-07-09T08:32 (+0m)" in bullets                  # the earliest
    assert "2026-07-09T08:36 (+4m)" in bullets                  # 4 minutes later
    assert "2026-07-15T10:32 (+6d 2h)" in bullets               # six days later
    # The offsets are what make "fixed 4 minutes later" vs "6 days later" legible without the
    # model subtracting datetimes on every line.


def test_the_core_note_is_still_first_and_marked():
    bullets = _annotated_bullets(_members(), "n2").splitlines()
    assert bullets[0].startswith("* ")
    assert "fixed the expiry unit" in bullets[0]
    assert all(b.startswith("- ") for b in bullets[1:])


def test_a_member_with_no_timestamp_keeps_its_text():
    bullets = _annotated_bullets([_Obs("n1", "no stamp here", "")], "")
    assert "no stamp here" in bullets


# --------------------------------------------------------------------------- the prompt itself

def test_the_default_states_the_temporal_contract():
    """The default has moved v3 -> v4 (which dropped `prospective`); the TIME contract is the
    part that must survive every bump, so assert it on whatever the default currently is."""
    assert DEFAULT_PROSE_VERSION == "v4"
    p = get_prose_prompt()
    assert "## TIME" in p
    assert "Do not compute your own dates" in p
    # The one instruction that cannot be got wrong: this prose is read at an unknown later time.
    assert 'Never describe time relative to "now"' in p


def test_v2_and_v3_take_the_same_format_keys():
    """The bump must be a prompt swap with no call-site change; only v1 differs."""
    rendered = {v: PROSE_PROMPTS[v].format(engram_block="B", bullets="N") for v in ("v2", "v3")}
    assert all("B" in r and "N" in r for r in rendered.values())


def test_v1_remains_resolvable():
    """Engrams rendered under v1 must stay reproducible, and it is still the better prompt for a
    small model — it asks for less."""
    assert "{cls}" in PROSE_PROMPTS["v1"]
    assert get_prose_prompt("v1") is PROSE_PROMPTS["v1"]


def test_an_unknown_version_fails_loudly():
    with pytest.raises(ValueError, match="unknown prose prompt version"):
        get_prose_prompt("v99")
