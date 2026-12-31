"""Lossless capture packing: whole spans of a turn per call, nothing cut."""
import re

import pytest

from cognition.ng_wpc_p import IdentitySynthesizer, WpcConfig, process_experience
from cognition.ng_wpc_p.conversation import ConversationWindow
from cognition.ng_wpc_p.packing import (DEFAULT_PACK_TOKENS, PACK_VERSION, budget_chars, pack_units,
                                        spans, turns)
from cognition.ng_wpc_p.segment import ClaimUnit, segment_events
from cognition.ng_wpc_p.source_filter import SOURCE_FILTER_VERSION
from cognition.ng_wpc_p.turn_render import render_turn_text


def msg(seq, text, role="user"):
    return {"seq": seq, "ts": "2026-10-27T12:00:00Z", "kind": "msg", "role": role, "text": text}


def call(seq, *names):
    return {"seq": seq, "ts": "2026-10-27T12:00:00Z", "kind": "tool", "role": "assistant",
            "text": "\n".join(f'[tool_use:{name}] {{"command":"step {seq}"}}' for name in names)}


def result(seq, text):
    return {"seq": seq, "ts": "2026-10-27T12:00:00Z", "kind": "tool", "role": "tool",
            "tool_status": "ok", "text": "[tool_result] " + text}


def experience(events, sid="pack"):
    return {"src": "claude-code", "sid": sid, "receivedAt": "2026-10-27T12:00:00Z", "events": events}


class TurnIdentity(IdentitySynthesizer):
    granularity = "turn"


def measure(events):
    return len(render_turn_text(ClaimUnit(kind="turn", events=events)))


def pack(events, pack_tokens=100, granularity="turn"):
    return pack_units(segment_events(events), granularity=granularity, pack_tokens=pack_tokens,
                      measure=measure, events=events)


def test_a_span_keeps_every_call_with_the_results_that_answer_it():
    events = [call(1, "Read", "Read"), result(2, "first"), result(3, "second"), call(4, "Bash"), result(5, "ok")]
    assert [[e["seq"] for e in span] for span in spans(events)] == [[1, 2, 3], [4, 5]]


def test_parts_stay_within_the_budget_and_together_hold_every_character():
    events = [msg(1, "Investigate the failing deploy.")]
    for seq in range(2, 40, 2):
        events += [call(seq, "Bash"), result(seq + 1, f"Step {seq} printed the deploy log line number {seq}. " * 6)]
    parts = pack(events)
    budget = budget_chars(100)
    assert len(parts) > 1 and all(not isinstance(p, ConversationWindow) for p in parts)
    assert all(measure(p.events) <= budget for p in parts)
    # Whole spans: a call is always in the same part as its result, so every line is paired.
    rendered = "\n".join(render_turn_text(p) for p in parts)
    assert "unrecorded" not in rendered and "(no output)" not in rendered
    assert all(e["text"].removeprefix("[tool_result] ").strip() in rendered for e in events if e["role"] == "tool")
    assert [e["seq"] for p in parts for e in p.events] == [e["seq"] for e in events]


def test_a_call_never_packs_two_user_turns_together():
    events = [msg(1, "First question?"), msg(2, "The first answer is short.", "assistant"),
              msg(3, "Second question?"), msg(4, "The second answer is short too.", "assistant")]
    assert [[u.kind for u in group] for group in turns(segment_events(events))] == [["user", "assistant"]] * 2
    assert [[e["seq"] for e in p.events] for p in pack(events, pack_tokens=DEFAULT_PACK_TOKENS)] == [[1, 2], [3, 4]]


def test_an_event_over_the_budget_becomes_lossless_slices_cut_at_sentences():
    long = "The rollback restored the previous release.\nIt wrapped this line mid sentence. " * 60
    events = [msg(1, "Why did the deploy roll back?"), msg(2, long, "assistant"), msg(3, "Thanks.")]
    parts = pack(events)
    slices = [p for p in parts if isinstance(p, ConversationWindow)]
    assert len(slices) > 1 and all(p.lossless for p in slices)
    assert "".join(p.events[0]["text"] for p in slices) == long
    assert all(p.events[0]["text"].endswith((". ", ".\n")) for p in slices[:-1]), "a slice ended mid-sentence"
    assert all(span["index"] == 1 for p in slices for span in p.source_spans)


def test_node_ids_are_unique_and_a_capture_supersedes_its_compact_ids():
    long = "The previous release served every request without error. " * 80
    events = [msg(1, "Check the release."), msg(2, "I will read the release log.", "assistant"),
              msg(3, long, "assistant"), msg(4, "The release is healthy.", "assistant")]
    report = process_experience(experience(events), synthesizer=TurnIdentity(), cfg=WpcConfig(pack_tokens=300))
    ids = [node["node_id"] for node in report.nodes]
    assert len(ids) == len(set(ids)) > 1
    # t2 formed this whole turn as one unit, `{src}:{sid}:1-4#k`; a lossless pass retracts it.
    assert report.stale_node_ids(["claude-code:pack:1-4#0", "claude-code:other:1-4#0"]) == ["claude-code:pack:1-4#0"]
    assert report.cache_granularity == f"turn:{PACK_VERSION}:300:{SOURCE_FILTER_VERSION}"


def test_the_budget_is_in_the_cache_key_and_unit_granularity_packs_each_unit_alone():
    events = [msg(1, "Short question?"), msg(2, "The answer is short enough.", "assistant")]
    unit = process_experience(experience(events), synthesizer=IdentitySynthesizer())
    assert unit.cache_granularity == f"unit:{PACK_VERSION}:{DEFAULT_PACK_TOKENS}:{SOURCE_FILTER_VERSION}"
    assert [n["node_id"] for n in unit.nodes] == ["claude-code:pack:1-1#0", "claude-code:pack:2-2#0"]
    turn = process_experience(experience(events), synthesizer=TurnIdentity())
    assert [re.sub(r"#\d+$", "", n["node_id"]) for n in turn.nodes] == ["claude-code:pack:1-2"]


@pytest.mark.parametrize("bad", [0, -1, True, 2.5])
def test_the_budget_must_be_a_positive_integer(bad):
    with pytest.raises(ValueError):
        budget_chars(bad)


def test_a_new_budget_retracts_what_the_old_packing_wrote_and_nothing_outside_the_turn():
    long = "The previous release served every request without error. " * 80
    events = [msg(1, "Check the release."), msg(2, "I will read the release log.", "assistant"),
              msg(3, long, "assistant"), msg(4, "Then I will run the health checks.", "assistant"),
              msg(5, "Every health check returned ok.", "assistant"),
              msg(6, "The release is healthy and every check passed.", "assistant")]
    small = process_experience(experience(events), synthesizer=TurnIdentity(), cfg=WpcConfig(pack_tokens=300))
    large = process_experience(experience(events), synthesizer=TurnIdentity(), cfg=WpcConfig(pack_tokens=8000))
    old = [n["node_id"] for n in small.nodes]
    new = {n["node_id"] for n in large.nodes}
    assert set(old) - new, "the fixture must pack differently under the two budgets"
    assert large.stale_node_ids(old) == sorted(set(old) - new)
    assert small.stale_node_ids(sorted(new)) == sorted(new - set(old))
    neighbours = ["claude-code:pack:6-9#0", "claude-code:pack:7-7#0", "claude-code:other:1-2#0", "claude-code:pack:doc:k:1#0"]
    assert large.stale_node_ids(neighbours) == []
