"""What of a trajectory reaches claim extraction: no tool activity, no signed or encrypted content."""
import copy
import json
import time
from pathlib import Path

import pytest

from cognition.ng_wpc_p import IdentitySynthesizer, process_experience
from cognition.ng_wpc_p.source_filter import (MAX_JSON_DEPTH, SOURCE_FILTER_VERSION, extraction_events,
                                               extraction_sources)
from cognition.ng_wpc_p.synthesizer import SynthesisResult, SynthesizedClaim
from cognition.ng_wpc_p.turn_render import render_turn_text

FIXTURES = Path(__file__).parent / "fixtures"
SIGNATURE = "EqQBCkgIARABGAIiQGs0aW1wbGUtb3BhcXVlLXNpZ25hdHVyZQ=="
ENCRYPTED = "gAAAAABpZmVybmV0LXRva2VuLWVuY3J5cHRlZC1yZWFzb25pbmc="


def event(seq, text, role="user", kind="msg", **extra):
    return {"seq": seq, "ts": "2026-11-07T00:00:00Z", "kind": kind, "role": role, "text": text, **extra}


def experience(events, sid="filter"):
    return {"src": "claude-code", "sid": sid, "receivedAt": "2026-11-07T00:00:00Z", "events": events}


class Recording:
    """A turn backend that records exactly what each model call would have been shown."""
    granularity = "turn"
    backend = "recording"

    def __init__(self):
        self.shown = []

    def synthesize(self, unit, context=()):
        self.shown.append(render_turn_text(unit))
        return SynthesisResult([SynthesizedClaim(unit.joined_text()[:200] or "empty", "semantic", unit.seqs)])

    def source_text(self, unit):
        return render_turn_text(unit)


def test_source_positions_survive_filtering_and_redaction():
    assert SOURCE_FILTER_VERSION == "sf1"
    events = [
        event(1, "Read my notes."),
        event(2, "[tool_result] notes", role="tool", kind="tool"),
        event(3, 'Notes are ready.\n[tool_use:Read] {"file":"notes.txt"}', role="assistant"),
    ]
    assert extraction_sources(events) == [
        (0, events[0]), (2, event(3, "Notes are ready.\n", role="assistant")),
    ]


def test_a_line_break_other_than_newline_does_not_open_a_marker():
    text = 'Prose\r[tool_use:Bash] {"command":"ls"}'
    assert extraction_events([event(1, text, role="assistant")])[0]["text"] == text


ADVERSARIAL = {
    "unclosed armor lines": "-----BEGIN MESSAGE-----" * 20_000,
    "repeated armor label": "-----BEGIN " + "MESSAGE" * 50_000,
    "whitespace run": " " * 200_000 + "x",
    "comma then whitespace": "," + " " * 200_000 + "x",
    "unterminated opaque value": '"signature": "' + "a" * 200_000,
    "unclosed call markers": "[tool_use:" + "\n[tool_use:" * 20_000,
    "result markers": "\n[tool_result]" * 20_000,
    "end lines before a begin": "-----END PGP SIGNATURE-----" * 20_000 + "-----BEGIN PGP SIGNATURE-----",
    # Nesting must neither recurse nor raise: a RecursionError would fail the whole experience.
    "nesting 100000 deep": "[" * 100_000 + "]" * 100_000,
    "a call input nested 200000 deep": "[tool_use:X] " + "[" * 200_000,
}


@pytest.mark.parametrize("text", ADVERSARIAL.values(), ids=ADVERSARIAL.keys())
def test_adversarial_text_is_filtered_in_linear_time(text):
    started = time.perf_counter()
    extraction_events([event(1, text, role="assistant")])
    assert time.perf_counter() - started < 1.0


def test_json_deeper_than_the_limit_is_plain_text():
    arrays = MAX_JSON_DEPTH - 1            # with the object inside, exactly MAX_JSON_DEPTH deep
    scrubbed = '{"signature": "' + SIGNATURE + '", "a": 1}'
    at_limit = "[" * arrays + scrubbed + "]" * arrays
    deeper = "[" * (arrays + 1) + scrubbed + "]" * (arrays + 1)
    assert extraction_events([event(1, at_limit)])[0]["text"] == "[" * arrays + '{"a":1}' + "]" * arrays
    # Deeper text keeps its own bytes; only the text rules (here, the opaque pair) apply.
    assert extraction_events([event(1, deeper)])[0]["text"] == "[" * (arrays + 1) + '{"a": 1}' + "]" * (arrays + 1)


# ---------------------------------------------------------------- tool activity

@pytest.mark.parametrize("step", [
    event(2, '[tool_use:Bash] {"command":"gh run list"}', role="assistant", kind="tool", tool_name="Bash"),
    event(2, "[tool_result] deploy.yml runs on main only", role="tool", kind="tool", tool_status="ok"),
    event(2, "The harness denied the tool before execution.", role="tool", kind="tool",
          tool_name="Bash", tool_status="denied"),
    event(2, "pytest failed: expiry compared in seconds", role="tool", kind="error", tool_status="error"),
    event(2, "API Error: 529 overloaded", role="system", kind="error"),
    event(2, "Ran the migration", role="assistant", kind="tool", tool_name="bash"),
    event(2, "contents of one.md", role="tool", kind="msg", tool_call_id="a"),
], ids=["call", "result", "denial", "tool-error", "error-step", "unmarked-tool-step", "tool-role-message"])
def test_every_tool_step_is_dropped(step):
    assert extraction_events([event(1, "Fix the deploy"), step]) == [event(1, "Fix the deploy")]


def test_a_message_keeps_its_prose_and_loses_its_calls():
    openai = event(3, 'Checking the runs.\n[tool_use:Bash | id:c1] {"command":"gh run list"}',
                   role="assistant", kind="tool", tool_calls=[{"id": "c1", "function": {"name": "Bash"}}])
    trailing = event(4, '[tool_use:Edit] {"file_path":"a.py"}\nThat fixes the unit mismatch.',
                     role="assistant", kind="tool", tool_name="Edit")
    raw_input = event(5, "Patching.\n[tool_use:apply_patch] *** Begin Patch\n*** Update File: a.py\n*** End Patch",
                      role="assistant", kind="tool")
    kept = extraction_events([openai, trailing, raw_input])
    assert kept == [{"seq": 3, "ts": openai["ts"], "kind": "msg", "role": "assistant", "text": "Checking the runs.\n"},
                    {"seq": 4, "ts": trailing["ts"], "kind": "msg", "role": "assistant",
                     "text": "\nThat fixes the unit mismatch."},
                    {"seq": 5, "ts": raw_input["ts"], "kind": "msg", "role": "assistant", "text": "Patching.\n"}]


def test_anthropic_blocks_keep_text_and_thinking_and_lose_tool_blocks_and_signatures():
    blocks = [{"type": "thinking", "thinking": "The workflow may be filtered.", "signature": SIGNATURE},
              {"type": "redacted_thinking", "data": ENCRYPTED},
              {"type": "text", "text": "Checking the deploy runs."},
              {"type": "tool_use", "id": "c1", "name": "Bash", "input": {"command": "gh run list"}},
              {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {"query": "x"}}]
    results = [{"type": "tool_result", "tool_use_id": "c1", "content": "deploy.yml runs on main"},
               {"type": "web_search_tool_result", "tool_use_id": "s1", "content": []}]
    kept = extraction_events([
        event(1, json.dumps(blocks), role="assistant", kind="tool", tool_calls=[{"id": "c1"}]),
        event(2, json.dumps(results), role="user", kind="tool", tool_results=[{"tool_call_id": "c1"}])])
    assert len(kept) == 1 and kept[0]["kind"] == "msg" and "tool_calls" not in kept[0]
    assert json.loads(kept[0]["text"]) == [{"type": "thinking", "thinking": "The workflow may be filtered."},
                                           {"type": "text", "text": "Checking the deploy runs."}]


def test_tool_placeholders_count_as_tool_segments():
    kept = extraction_events([event(1, "Searching the docs.\n[server_tool_use]", role="assistant", kind="tool"),
                              event(2, "[web_search_tool_result]", role="assistant", kind="tool")])
    assert [(e["seq"], e["kind"], e["text"]) for e in kept] == [(1, "msg", "Searching the docs.\n")]


# ---------------------------------------------------------------- signed or encrypted content

def test_opaque_placeholders_and_signature_only_blocks_are_dropped():
    kept = extraction_events([
        event(1, "[thinking] Plan the fix.\n[redacted_thinking]", role="assistant"),
        event(2, "[encrypted_content]", role="assistant"),
        event(3, json.dumps([{"type": "thinking", "thinking": "", "signature": SIGNATURE}]), role="assistant"),
        event(4, json.dumps({"type": "redacted_thinking", "data": ENCRYPTED}), role="assistant"),
        event(5, json.dumps({"type": "reasoning", "summary": [], "encrypted_content": ENCRYPTED}), role="assistant")])
    assert [(e["seq"], e["text"]) for e in kept] == [(1, "[thinking] Plan the fix.\n")]


def test_opaque_keys_go_wherever_json_carries_them():
    reasoning = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "planning"}],
                 "encrypted_content": ENCRYPTED, "nested": {"encryptedContent": ENCRYPTED, "keep": 1}}
    prose = f'The payload was {{"a": 1, "signature": "{SIGNATURE}", "b": "x\\"y"}} and {{"encrypted_content": "{ENCRYPTED}", "c": 3}}.'
    kept = extraction_events([event(1, json.dumps(reasoning), role="assistant"), event(2, prose)])
    assert json.loads(kept[0]["text"]) == {"type": "reasoning", "nested": {"keep": 1},
                                           "summary": [{"type": "summary_text", "text": "planning"}]}
    assert kept[1]["text"] == 'The payload was {"a": 1, "b": "x\\"y"} and {"c": 3}.'
    assert all(SIGNATURE not in e["text"] and ENCRYPTED not in e["text"] for e in kept)


@pytest.mark.parametrize("label", ["PGP SIGNATURE", "PGP MESSAGE", "SSH SIGNATURE",
                                   "ENCRYPTED PRIVATE KEY", "AGE ENCRYPTED FILE"])
def test_armored_signed_and_encrypted_blocks_are_removed(label):
    text = f"Here is the release tag.\n-----BEGIN {label}-----\n\niQIzBAABCAAdFiEE\n=abcd\n-----END {label}-----\nIt verifies."
    assert extraction_events([event(1, text)])[0]["text"] == "Here is the release tag.\n\nIt verifies."


def test_a_clearsigned_message_keeps_its_text_and_loses_only_its_signature():
    text = ("-----BEGIN PGP SIGNED MESSAGE-----\nHash: SHA256\n\nShip v1.2 on Friday.\n"
            "-----BEGIN PGP SIGNATURE-----\niQIz\n-----END PGP SIGNATURE-----")
    kept = extraction_events([event(1, text)])[0]["text"]
    assert "Ship v1.2 on Friday." in kept and "iQIz" not in kept


def test_an_armored_block_inside_a_json_text_block_is_removed_too():
    text = json.dumps([{"type": "text", "text": "Signed:\n-----BEGIN PGP SIGNATURE-----\niQIz\n-----END PGP SIGNATURE-----"}])
    assert json.loads(extraction_events([event(1, text, role="assistant")])[0]["text"]) == [
        {"type": "text", "text": "Signed:\n"}]


# ---------------------------------------------------------------- shape guarantees

def test_untouched_steps_are_returned_as_is_and_the_input_is_never_mutated():
    steps = [event(1, "Fix the failing test"), event(2, "[thinking] The unit is wrong.", role="assistant"),
             event(3, '[tool_use:Bash] {"command":"pytest"}', role="assistant", kind="tool", tool_name="Bash"),
             event(4, f'see {{"signature": "{SIGNATURE}"}}'), "not a step", event(5, "   ")]
    before = copy.deepcopy(steps)
    kept = extraction_sources(steps)
    assert steps == before
    assert [index for index, _ in kept] == [0, 1, 3]
    assert kept[0][1] is steps[0] and kept[1][1] is steps[1]
    assert kept[2][1] == {**steps[3], "text": "see {}"}


# ---------------------------------------------------------------- extraction, end to end

@pytest.mark.parametrize("windowed", [True, False], ids=["windowed", "packed"])
def test_a_capture_never_shows_its_tool_steps_to_the_model(windowed):
    raw = json.loads((FIXTURES / "experience_ops_session.json").read_text())
    raw["events"][1]["text"] += f"\n[redacted_thinking]\n{json.dumps({'signature': SIGNATURE})}"
    synth = Recording()
    result = process_experience(raw, synthesizer=synth, windowed=windowed)
    shown = "\n".join(synth.shown)
    assert shown and all(marker not in shown for marker in ("[tool_use:", "[tool_result]", "tool Bash",
                                                            "redacted_thinking", SIGNATURE))
    cited = {seq for node in result.nodes for seq in node["frame"]["provenance"]["source_seqs"]}
    assert cited and cited <= {261, 262, 267}
    assert result.cache_granularity.endswith(f":{SOURCE_FILTER_VERSION}")
    # Every tool step still owns its id space, so a reprocess retracts what an earlier pass took.
    assert result.superseded_prefixes == [f"claude-code:fixture-ops-session:{seq}-" for seq in range(261, 268)]
    if windowed:
        assert result.owned_unit_prefixes == [f"claude-code:fixture-ops-session:{seq}-{seq}#" for seq in range(261, 268)]
        assert result.stale_node_ids(["claude-code:fixture-ops-session:263-263#0"]) == [
            "claude-code:fixture-ops-session:263-263#0"]


@pytest.mark.parametrize("windowed", [True, False], ids=["windowed", "packed"])
def test_an_all_tool_experience_makes_no_model_call(windowed):
    raw = experience([event(1, '[tool_use:Read] {"file_path":"a.md"}', role="assistant", kind="tool", tool_name="Read"),
                      event(2, "[tool_result] # A", role="tool", kind="tool", tool_status="ok")])
    synth = Recording()
    result = process_experience(raw, synthesizer=synth, windowed=windowed)
    assert synth.shown == [] and result.nodes == [] and result.rejected == []
    assert result.superseded_prefixes == ["claude-code:filter:1-", "claude-code:filter:2-"]


def test_a_span_on_a_step_the_filter_changed_says_its_offsets_are_filtered():
    raw = experience([event(1, "Why does the deploy skip?"),
                      event(2, 'The runs say main only.\n[tool_use:Bash | id:c1] {"command":"gh run list"}',
                            role="assistant", kind="tool", tool_calls=[{"id": "c1"}]),
                      event(3, "contents", role="tool", kind="tool", tool_call_id="c1"),
                      event(4, "So the deploy only runs on main.", role="assistant")])
    result = process_experience(raw, synthesizer=IdentitySynthesizer(), windowed=True)
    spans = {node["frame"]["provenance"]["source_seqs"][0]: node["metadata"]["source_spans"][0]
             for node in result.nodes}
    assert spans[2]["index"] == 1 and spans[2]["filtered"] is True
    assert "filtered" not in spans[1] and "filtered" not in spans[4]
    # Untouched offsets are the caller's own.
    assert raw["events"][3]["text"][spans[4]["start"]:spans[4]["end"]] == "So the deploy only runs on main."


def test_on_units_hears_the_units_extraction_runs():
    raw = experience([event(1, "Fix the deploy"),
                      event(2, '[tool_use:Bash] {"command":"ls"}', role="assistant", kind="tool"),
                      event(3, "It only runs on main.", role="assistant")])
    for windowed in (True, False):
        heard, synth = [], Recording()
        process_experience(raw, synthesizer=synth, windowed=windowed, on_units=heard.append)
        assert heard == [len(synth.shown)]


def test_source_spans_still_name_the_step_in_the_experience_itself():
    raw = experience([event(1, "Why does the deploy skip?"),
                      event(2, '[tool_use:Bash] {"command":"gh run list"}', role="assistant", kind="tool"),
                      event(3, "[tool_result] filtered to main", role="tool", kind="tool"),
                      event(4, "The deploy workflow only runs on main.", role="assistant")])
    result = process_experience(raw, synthesizer=IdentitySynthesizer(), windowed=True)
    spans = {node["frame"]["provenance"]["source_seqs"][0]: node["metadata"]["source_spans"][0]["index"]
             for node in result.nodes}
    assert spans == {1: 0, 4: 3}
