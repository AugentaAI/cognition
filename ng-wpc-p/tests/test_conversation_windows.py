"""Windowed extraction sees every source slice, without changing ordinary turn compaction."""
import json

import pytest
from cognition.ng_wpc_p import IdentitySynthesizer, process_experience
from cognition.ng_wpc_p.conversation import (CALL_INPUT_CHARS, DEFAULT_WINDOW_CHARS, MAX_WINDOW_EVENTS,
                                            conversation_windows, render_window_text,
                                            window_literal_evidence)
from cognition.ng_wpc_p.model_io import span_text, render_messages
from cognition.ng_wpc_p.segment import ClaimUnit
from cognition.ng_wpc_p.turn_render import render_turn_text


def event(seq, text, **extra):
    return {"seq": seq, "text": text, "role": "user", "kind": "msg", **extra}


def test_million_character_message_has_exact_source_coverage_and_all_sentinels_in_model_text():
    text = "EARLY_SENTINEL " + "word " * 100_000 + " MIDDLE_SENTINEL " + "word " * 100_000 + " LATE_SENTINEL"
    windows = conversation_windows([event(7, text)])
    assert "".join(unit.events[0]["text"] for unit in windows) == text
    assert all(len(unit.events[0]["text"]) <= DEFAULT_WINDOW_CHARS for unit in windows)
    spans = [unit.source_spans[0] for unit in windows]
    assert spans[0]["start"] == 0 and spans[-1]["end"] == len(text)
    assert all(left["end"] == right["start"] for left, right in zip(spans, spans[1:]))
    # Every cut falls after a word break, so no slice splits a word.
    assert all(unit.events[0]["text"][-1].isspace() for unit in windows[:-1])
    assert all(not unit.events[0]["text"][0].isspace() for unit in windows[1:])
    rendered = "\n".join(render_turn_text(unit) for unit in windows)
    assert all(sentinel in rendered for sentinel in ("EARLY_SENTINEL", "MIDDLE_SENTINEL", "LATE_SENTINEL"))
    assert "chars omitted" not in rendered
    assert all(span_text(unit) == render_window_text(unit) for unit in windows)
    assert all(unit.events[0]["text"] in render_messages(unit, ())[1]["content"] for unit in windows)


def test_oversized_tool_result_keeps_full_text_and_original_call_relationships():
    call = event(10, '[tool_use:Bash] {"command":"check-auth"}', role="assistant", kind="tool",
                 tool_name="Bash", tool_call_id="call_one")
    result = event(11, "[tool_result] EARLY_RESULT " + "data " * 5000 + " MIDDLE_RESULT "
                   + "data " * 5000 + " LATE_RESULT", role="tool", kind="tool",
                   tool_name="Bash", tool_call_id="call_one", tool_status="ok")
    windows = conversation_windows([call, result])
    pieces = [event["text"] for window in windows for event, span in zip(window.events, window.source_spans)
              if span["index"] == 1]
    assert "".join(pieces) == result["text"]
    # The call is only a call, shown whole with every slice of its result, so it has no window.
    assert all(window.seqs == [11] for window in windows)
    for window in windows:
        assert {row["seq"] for row in window.related} == {10, 11}
        assert all(row["tool_call_id"] == "call_one" for row in window.related)
        assert window.related[0]["arguments"] == {"command": "check-auth"}
        assert '"arguments":{"command":"check-auth"}' in render_window_text(window)


def test_window_node_ids_preserve_seq_and_numeric_ordinal_grammar_without_collisions():
    text = "The authentication service compares expiry values in seconds. " * 400
    experience = {"src": "service", "sid": "huge", "receivedAt": "2026-10-14T00:00:00Z",
                  "events": [event(17, text)]}
    batches = []
    result = process_experience(experience, synthesizer=IdentitySynthesizer(), windowed=True,
                                on_batch=lambda index, nodes: batches.append((index, nodes)))
    ids = [node["node_id"] for node in result.nodes]
    assert len(ids) > 1 and len(set(ids)) == len(ids)
    assert all(node_id.startswith("service:huge:17-17#") and node_id.split("#")[1].isdigit()
               for node_id in ids)
    assert all(node["frame"]["provenance"]["source_seqs"] == [17] for node in result.nodes)
    assert all(node["metadata"]["source_spans"][0]["seq"] == 17 for node in result.nodes)
    assert result == process_experience(experience, synthesizer=IdentitySynthesizer(), windowed=True)


def test_ordinary_turns_and_windows_both_keep_every_character():
    """The ordinary turn renderer no longer compacts; packing bounds a call instead."""
    text = "EARLY " + "content " * 20_000 + " MIDDLE " + "content " * 20_000 + " LATE"
    ordinary = render_turn_text(ClaimUnit(kind="turn", events=[event(1, text)]))
    assert text in ordinary and "chars omitted" not in ordinary
    windows = conversation_windows([event(1, text)])
    assert "MIDDLE" in "\n".join(render_turn_text(unit) for unit in windows)


def test_each_event_has_a_fixed_window_and_empty_event_windows_remain_bounded():
    call = event(1, "Reading it.\n[tool_use:Read] file", role="assistant", kind="tool", tool_call_id="read")
    result = event(2, "[tool_result] file contents", role="tool", kind="tool", tool_call_id="read")
    windows = conversation_windows([call, result])
    assert len(windows) == 2 and [window.seqs for window in windows] == [[1], [2]]
    empty = conversation_windows([event(seq, "") for seq in range(1000)])
    assert all(len(window.events) <= MAX_WINDOW_EVENTS for window in empty)
    assert sum(len(window.events) for window in empty) == 1000


def test_appending_history_keeps_previous_windows_node_prefixes_and_ordinals():
    history = [event(3, "A " * 7000),
               event(4, "call arguments", role="assistant", kind="tool",
                     tool_calls=[{"id": "a", "function": {"name": "read"}}])]
    appended = history + [event(5, "full result", role="tool", kind="tool", tool_call_id="a"),
                          event(6, "new user message")]
    before, after = conversation_windows(history), conversation_windows(appended)
    assert before == after[:len(before)]
    assert [(window.seqs, window.window_index, window.source_spans) for window in before] == [
        (window.seqs, window.window_index, window.source_spans) for window in after[:len(before)]]
    base = {"src": "service", "sid": "growing", "receivedAt": "2026-10-14T00:00:00Z"}
    old_nodes = process_experience({**base, "events": history}, synthesizer=IdentitySynthesizer(), windowed=True).nodes
    new_nodes = process_experience({**base, "events": appended}, synthesizer=IdentitySynthesizer(), windowed=True).nodes
    assert [node["node_id"] for node in old_nodes] == [node["node_id"] for node in new_nodes[:len(old_nodes)]]


def test_native_parallel_tools_keep_primary_arguments_results_and_all_call_references():
    calls = [{"id": f"t{index}", "function": {"name": f"tool{index}"}} for index in range(100)]
    history = [event(10, "OPENAI FULL ARGUMENT EARLY " + "args " * 4000 + " LATE", role="assistant",
                     kind="tool", tool_calls=calls),
               event(11, '[{"type":"tool_result","tool_use_id":"t99","content":"ANTHROPIC FULL RESULT"}]',
                     role="user", kind="tool", tool_results=[{"tool_call_id": "t99", "is_error": False}])]
    windows = conversation_windows(history)
    assert "".join(window.events[0]["text"] for window in windows if window.seqs == [10]) == history[0]["text"]
    result_window = windows[-1]
    assert {row["seq"] for row in result_window.related} == {10, 11}
    assert result_window.related[0]["tool_call_id"] == "t99"
    assert result_window.related[0]["tool_name"] == "tool99"
    assert "ANTHROPIC FULL RESULT" in render_window_text(result_window)
    assert "OPENAI FULL ARGUMENT" not in render_window_text(result_window)


def test_delta_group_keeps_source_node_ids_when_earlier_history_is_absent():
    before = [event(seq, f"Prior unrelated source observation {seq}.") for seq in range(14)]
    group = [event(14, "The build configuration needs a full read. " * 300, role="assistant"),
             event(15, "Build configuration describes this project and its dependencies. " * 300)]
    extra = event(16, "A new source observation arrives after the long messages.")
    base = {"src": "service", "sid": "delta", "receivedAt": "2026-10-14T00:00:00Z"}
    full = process_experience({**base, "events": before + group}, synthesizer=IdentitySynthesizer(), windowed=True)
    delta = process_experience({**base, "events": group + [extra]}, synthesizer=IdentitySynthesizer(), windowed=True)
    full_ids = [node["node_id"] for node in full.nodes if node["frame"]["provenance"]["source_seqs"][0] in (14, 15)]
    delta_ids = [node["node_id"] for node in delta.nodes if node["frame"]["provenance"]["source_seqs"][0] in (14, 15)]
    assert len(full_ids) > 2 and full_ids == delta_ids
    for seq in (14, 15):
        slices = [unit.slice_index for unit in conversation_windows(group) if unit.seqs == [seq]]
        assert slices == list(range(len(slices))) and len(slices) > 1
    assert full.nodes[14]["metadata"]["conversation_window"] != delta.nodes[0]["metadata"]["conversation_window"]
    assert full.nodes[14]["metadata"]["conversation_slice"] == delta.nodes[0]["metadata"]["conversation_slice"] == 0


def _slices(text, max_chars=DEFAULT_WINDOW_CHARS):
    return [unit.events[0]["text"] for unit in conversation_windows([event(1, text)], max_chars=max_chars)]


def test_long_message_is_cut_at_its_best_break_in_each_slice_second_half():
    """The same text as a message or as a document is cut where d2 would cut it."""
    paragraph = "The deploy runbook names the rollback owner and the paging channel. " * 20
    text = (paragraph + "\n\n") * 8
    slices = _slices(text)
    assert "".join(slices) == text and len(slices) > 1
    # A paragraph break beats the many sentence ends and spaces later in the same slice.
    assert all(piece.endswith("\n\n") for piece in slices[:-1])
    lines = _slices(("A line of build output that ends without a full stop\n") * 300)
    assert all(piece.endswith("\n") for piece in lines[:-1])
    sentences = _slices("The retry budget is three attempts. " * 400)
    assert all(piece.endswith(". ") for piece in sentences[:-1])


def test_a_break_only_in_the_first_half_still_hard_cuts_and_text_without_breaks_is_unchanged():
    early = "Short opening. " + "x" * 20_000
    assert _slices(early, 1000)[0] == early[:1000]
    solid = "y" * 13_000
    assert [len(piece) for piece in _slices(solid)] == [6000, 6000, 1000]


def test_cut_points_depend_only_on_the_event_so_appended_history_keeps_them():
    text = ("Every slice keeps its own boundary. " * 50 + "\n") * 40
    alone = conversation_windows([event(1, text)])
    later = conversation_windows([event(1, text), event(2, "A later message.")])
    assert [unit.source_spans for unit in alone] == [unit.source_spans for unit in later[:len(alone)]]


def test_duplicate_source_seq_is_refused_before_windowed_model_calls():
    with pytest.raises(ValueError, match="seq values must be unique"):
        conversation_windows([event(1, "one"), event(1, "edited or duplicate")])


def test_a_sentence_end_outranks_a_line_break_in_wrapped_prose():
    """cw8: wrapped prose breaks lines mid-sentence, so a line break is a worse cut."""
    prose = "The deploy runbook names the rollback owner\nand the paging channel for the service. " * 200
    slices = _slices(prose)
    assert len(slices) > 1 and all(piece.endswith("service. ") for piece in slices[:-1])


def test_line_structured_text_is_cut_between_lines_even_with_sentences_inside_them():
    """A CSV export, a log or code: the line is the unit, so a ". " inside one never splits it."""
    rows = "".join(f'{i},"Shipped. Follow up next week",ok\n' for i in range(600))
    slices = _slices(rows)
    assert len(slices) > 1 and all(piece.endswith("ok\n") for piece in slices[:-1])


@pytest.mark.parametrize("line", [
    'user{i},"Shipped. Follow up next week",ok\n',
    "info: worker {i} finished the batch. Retrying the next one in 3s\n",
    "const value{i} = load(config); // Reads the file. Then parses it\n",
])
def test_a_tools_output_is_cut_between_lines_whatever_its_lines_start_with(line):
    """Rows, log lines and code that start lowercase are still lines."""
    output = "".join(line.format(i=i) for i in range(600))
    call = event(1, '[tool_use:Bash] {"command":"cat export"}', role="assistant", kind="tool", tool_call_id="c")
    result = event(2, "[tool_result] " + output, role="tool", kind="tool", tool_call_id="c")
    pieces = [w.events[0]["text"] for w in conversation_windows([call, result]) if w.seqs == [2]]
    assert len(pieces) > 1 and all(piece.endswith("\n") for piece in pieces[:-1])


def test_rows_pasted_into_a_message_are_detected_by_their_delimiters():
    rows = "".join(f'user{i},"Shipped. Follow up next week",ok\n' for i in range(600))
    slices = _slices(rows)
    assert len(slices) > 1 and all(piece.endswith("ok\n") for piece in slices[:-1])


def tool_group(call_text, **call_extra):
    call = event(1, call_text, role="assistant", kind="tool", **call_extra)
    result = event(2, "[tool_result] The deploy workflow runs on main only.", role="tool", kind="tool",
                   tool_call_id="c1", tool_status="ok")
    return [event(0, "Why did the deploy not run?"), call, result]


@pytest.mark.parametrize("call_text, extra", [
    ('[tool_use:Bash | id:c1] {"command":"gh run list --workflow deploy.yml"}',
     {"tool_calls": [{"id": "c1", "function": {"name": "Bash"}}]}),
    ('[{"type":"tool_use","id":"c1","name":"Bash","input":{"command":"gh run list --workflow deploy.yml"}}]',
     {"tool_calls": [{"id": "c1", "function": {"name": "Bash"}}]}),
    ('[tool_use:Bash] {"command":"gh run list --workflow deploy.yml"}', {"tool_call_id": "c1", "tool_name": "Bash"}),
], ids=["openai", "anthropic", "capture"])
def test_call_only_message_has_no_window_and_its_input_is_shown_whole_with_its_result(call_text, extra):
    windows = conversation_windows(tool_group(call_text, **extra))
    assert [window.seqs for window in windows] == [[0], [2]]
    reference = windows[1].related[0]
    assert reference["seq"] == 1 and reference["tool_call_id"] == "c1"
    assert reference["arguments"] == {"command": "gh run list --workflow deploy.yml"}
    assert "gh run list --workflow deploy.yml" in render_window_text(windows[1])
    assert "gh run list --workflow deploy.yml" in window_literal_evidence(windows[1]), "shown, so it attests"


@pytest.mark.parametrize("call_text", [
    'Checking the runs.\n[tool_use:Bash | id:c1] {"command":"gh run list"}',
    '[tool_use:Bash | id:c1] {"command":"gh run list"}\nThat should show it.',
    '[{"type":"thinking","thinking":"The workflow may be filtered."},'
    '{"type":"tool_use","id":"c1","name":"Bash","input":{"command":"gh run list"}}]',
], ids=["prose-before", "text-after", "thinking"])
def test_a_call_with_anything_else_in_its_message_keeps_its_window(call_text):
    windows = conversation_windows(tool_group(call_text, tool_calls=[{"id": "c1", "function": {"name": "Bash"}}]))
    assert [window.seqs for window in windows] == [[0], [1], [2]]
    assert windows[1].events[0]["text"] == call_text


def test_an_input_too_long_to_show_whole_keeps_its_window_and_its_result_sees_the_primary_field():
    content = "Deploys run on main only. " * (CALL_INPUT_CHARS // 20)
    call_text = '[tool_use:Write | id:c1] ' + json.dumps({"file_path": "deploy/README.md", "content": content})
    windows = conversation_windows(tool_group(call_text, tool_calls=[{"id": "c1", "function": {"name": "Write"}}]))
    assert [window.seqs for window in windows] == [[0], [1], [2]]
    assert windows[2].related[0]["arguments"] == "deploy/README.md"
    assert content not in render_window_text(windows[2])
    long_path = "x" * (2 * CALL_INPUT_CHARS)
    windows = conversation_windows(tool_group(f'[tool_use:Read | id:c1] {{"file_path": "{long_path}"}}',
                                              tool_calls=[{"id": "c1", "function": {"name": "Read"}}]))
    bounded = windows[-1].related[0]["arguments"]
    assert len(bounded) == CALL_INPUT_CHARS and bounded.endswith("…") and len(windows) == 3


def test_a_call_whose_result_is_not_in_this_request_keeps_its_window_until_the_result_arrives():
    group = tool_group('[tool_use:Bash | id:c1] {"command":"gh run list"}',
                       tool_calls=[{"id": "c1", "function": {"name": "Bash"}}])
    assert [window.seqs for window in conversation_windows(group[:2])] == [[0], [1]]
    assert [window.seqs for window in conversation_windows(group)] == [[0], [2]]
    base = {"src": "service", "sid": "split", "receivedAt": "2026-10-27T00:00:00Z"}
    before = process_experience({**base, "events": group[:2]}, synthesizer=IdentitySynthesizer(), windowed=True)
    after = process_experience({**base, "events": group}, synthesizer=IdentitySynthesizer(), windowed=True)
    # Extraction drops tool steps whether or not the result has arrived (`source_filter`), and
    # each still owns its id space, so a request retracts whatever an earlier pass took from it.
    for report in (before, after):
        assert [node["frame"]["provenance"]["source_seqs"] for node in report.nodes] == [[0]]
    assert before.owned_unit_prefixes == [f"service:split:{seq}-{seq}#" for seq in (0, 1)]
    assert after.owned_unit_prefixes == [f"service:split:{seq}-{seq}#" for seq in (0, 1, 2)]
    assert after.stale_node_ids(["service:split:1-1#0", "service:split:2-2#0"]) == [
        "service:split:1-1#0", "service:split:2-2#0"]


def test_parallel_calls_skip_only_when_every_call_is_shown_whole_and_answered():
    calls = [{"id": "a", "function": {"name": "Read"}}, {"id": "b", "function": {"name": "Read"}}]
    text = '[tool_use:Read | id:a] {"file_path":"one.md"}\n[tool_use:Read | id:b] {"file_path":"two.md"}'
    answer = lambda seq, call_id: event(seq, f"contents of {call_id}", role="tool", kind="tool", tool_call_id=call_id)
    both = [event(1, text, role="assistant", kind="tool", tool_calls=calls), answer(2, "a"), answer(3, "b")]
    windows = conversation_windows(both)
    assert [window.seqs for window in windows] == [[2], [3]]
    assert [window.related[0]["arguments"] for window in windows] == [{"file_path": "one.md"}, {"file_path": "two.md"}]
    assert [window.seqs for window in conversation_windows(both[:2])] == [[1], [2]]
