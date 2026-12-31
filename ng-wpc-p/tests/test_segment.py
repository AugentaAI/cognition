"""Pure input->output tests for deterministic pre-LLM segmentation."""
import json
from pathlib import Path

from cognition.ng_wpc_p.segment import derive_terminal_state, segment_events

FIXTURES = Path(__file__).parent / "fixtures"


def test_chrome_and_assistant_fragments_are_noise_but_short_user_asks_survive():
    texts = [("user", "Base directory for this skill: /skill"),
             ("user", "Fix it"), ("assistant", "The"),
             ("assistant", "I found the failure"),
             ("user", "[Request interrupted by user for tool use]")]
    events = [dict(seq=i, kind="msg", role=role, text=text) for i, (role, text) in enumerate(texts)]
    assert [u.seqs for u in segment_events(events)] == [[1], [3]]


def _load_events(name: str):
    return json.loads((FIXTURES / name).read_text())["events"]


# ------------------------------------------------------------------ terminal state (frame input)

def test_terminal_state_is_resolved_on_a_clean_completion():
    assert derive_terminal_state(_load_events("experience_claude.json")) == "resolved"


def test_terminal_state_is_neutral_with_no_outcome_events():
    assert derive_terminal_state([{"seq": 1, "kind": "msg", "text": "hello"}]) == ""
    assert derive_terminal_state([]) == ""


def test_terminal_state_is_neutral_when_the_last_outcome_aborted():
    events = [{"kind": "outcome", "tool_status": "ok", "text": "done"},
              {"kind": "outcome", "tool_status": "error", "text": "aborted by user"}]
    assert derive_terminal_state(events) == ""


def test_terminal_state_reads_the_last_outcome_signal_not_the_first():
    events = [{"kind": "outcome", "tool_status": "error", "text": "failed"},
              {"kind": "outcome", "tool_status": "ok", "text": "task complete"}]
    assert derive_terminal_state(events) == "resolved"


def test_terminal_state_ignores_non_outcome_events():
    events = [{"kind": "tool", "tool_status": "error", "text": "a failing tool call"},
              {"kind": "outcome", "tool_status": "ok", "text": "task complete"}]
    assert derive_terminal_state(events) == "resolved"


def test_claude_fixture_segments_into_expected_units():
    units = segment_events(_load_events("experience_claude.json"))
    # noise dropped: seq 10 (bare session) and seq 11 (system-reminder) never appear anywhere.
    all_seqs = [s for u in units for s in u.seqs]
    assert 10 not in all_seqs
    assert 11 not in all_seqs

    kinds = [u.kind for u in units]
    assert kinds == ["user", "assistant", "tool", "assistant", "outcome"]

    user, assistant1, tool, assistant2, outcome = units
    assert user.seqs == [12]
    # a contiguous assistant run (13, 14) merges into ONE unit.
    assert assistant1.seqs == [13, 14]
    # the tool run absorbs Read(15), the empty-text-but-tool_name Edit(16), the error(17), and
    # the retry(18) -- one unit for the whole call/fail/retry chain, per the retry guidance.
    assert tool.seqs == [15, 16, 17, 18]
    assert assistant2.seqs == [19]
    assert outcome.seqs == [20]


def test_claude_fixture_tool_unit_keeps_empty_text_event_with_tool_name():
    units = segment_events(_load_events("experience_claude.json"))
    tool_unit = next(u for u in units if u.kind == "tool")
    edit_event = next(e for e in tool_unit.events if e.get("tool_name") == "Edit")
    assert edit_event["text"] == ""          # structurally meaningful despite empty text
    assert "Edit" not in tool_unit.joined_text()   # joined_text skips events with no text


def test_codex_fixture_segments_into_expected_units():
    units = segment_events(_load_events("experience_codex.json"))
    all_seqs = [s for u in units for s in u.seqs]
    assert 0 not in all_seqs                  # bare session marker dropped
    assert 8 not in all_seqs                  # trailing harness caveat dropped

    kinds = [u.kind for u in units]
    assert kinds == ["user", "assistant", "tool", "assistant", "tool", "outcome"]

    user, assistant1, tool1, assistant2, tool2, outcome = units
    assert user.seqs == [1]
    assert assistant1.seqs == [2]
    # two consecutive tool calls with NO error between them still merge into one unit.
    assert tool1.seqs == [3, 4]
    assert assistant2.seqs == [5]
    assert tool2.seqs == [6]
    assert outcome.seqs == [7]


def test_unit_ordering_is_source_order():
    units = segment_events(_load_events("experience_codex.json"))
    seqs = [u.min_seq for u in units]
    assert seqs == sorted(seqs)


def test_joined_text_is_newline_joined_nonempty_texts():
    units = segment_events(_load_events("experience_codex.json"))
    tool1 = next(u for u in units if u.seqs == [3, 4])
    assert tool1.joined_text() == (
        "Ran gh run view 12345 --log-failed\nRan pytest -k test_deploy: 1 failed")


def test_empty_events_list_segments_to_no_units():
    assert segment_events([]) == []


def test_non_dict_items_are_skipped_defensively():
    assert segment_events([None, "garbage", 42]) == []


def test_a_lone_error_with_no_preceding_tool_call_still_forms_a_tool_unit():
    events = [{"kind": "error", "role": "tool", "tool_name": "Bash", "seq": 1,
              "text": "command not found"}]
    units = segment_events(events)
    assert len(units) == 1
    assert units[0].kind == "tool"
    assert units[0].seqs == [1]


def test_bare_command_echo_is_dropped_even_without_the_caveat_wrapper():
    events = [
        {"kind": "msg", "role": "user", "seq": 1,
         "text": "<command-name>/effort</command-name>\n<command-message>effort</command-message>"
                "\n<command-args>high</command-args>"},
        {"kind": "msg", "role": "user", "seq": 2, "text": "Now fix the failing test in auth.py"},
    ]
    units = segment_events(events)
    assert len(units) == 1
    assert units[0].seqs == [2]


# ------------------------------------------------------------------ seq typing (float producers)

def test_float_seqs_are_accepted_and_coerced():
    events = [
        {"kind": "msg", "role": "user", "seq": 1.0, "text": "fix the failing deploy"},
        {"kind": "msg", "role": "assistant", "seq": 2.0, "text": "Checking the workflow logs"},
        {"kind": "tool", "role": "tool", "tool_name": "Bash", "seq": 3.0, "text": "Ran gh run view"},
    ]
    units = segment_events(events)
    assert [u.seqs for u in units] == [[1], [2], [3]]
    assert all(isinstance(s, int) for u in units for s in u.seqs)
    assert [(u.min_seq, u.max_seq) for u in units] == [(1, 1), (2, 2), (3, 3)]


def test_bool_seq_is_not_treated_as_a_number():
    """`isinstance(True, int)` is True in Python, so a bool `seq` would silently become 1 and
    collide with a real seq 1. A bool is a producer bug: it must not enter the id space."""
    events = [{"kind": "msg", "role": "user", "seq": True, "text": "a bool seq"}]
    units = segment_events(events)
    assert len(units) == 1
    assert units[0].seqs == []


def test_non_finite_and_non_numeric_seqs_are_ignored():
    events = [{"kind": "msg", "role": "user", "seq": float("nan"), "text": "nan seq"},
              {"kind": "msg", "role": "assistant", "seq": "7", "text": "a string seq"},
              {"kind": "msg", "role": "assistant", "seq": float("inf"), "text": "an inf seq"}]
    assert [u.seqs for u in segment_events(events)] == [[], []]
