import pytest

from cognition.ng_wpc_p.segment import ClaimUnit
from cognition.ng_wpc_p.turn_render import render_turn_text, render_turn_messages


def event(seq, text, role="assistant", kind="tool", **extra):
    return dict(seq=seq, text=text, role=role, kind=kind, **extra)


def turn(*events):
    return ClaimUnit(kind="turn", events=list(events))


def test_pairing_parallel_calls_and_thinking():
    unit = turn(event(1, "[thinking] Read both files first.\n[tool_use:Read] {\"file_path\":\"a.py\"}\n[tool_use:Read] {\"file_path\":\"b.py\"}"),
                event(2, "[tool_result] first\n[tool_result] second", "tool", tool_status="ok"))
    text = render_turn_text(unit)
    assert "[seq 1 | agent] [thinking] Read both files first." in text
    assert 'Read ok] {"file_path":"a.py"} → first' in text
    assert 'Read ok] {"file_path":"b.py"} → second' in text
    assert text == render_turn_text(unit)
    assert render_turn_messages(unit, (), "v3")[1]["content"] == text


def test_v4_closes_the_turn_with_a_reminder_after_any_injected_reply_rule():
    """An unattended run's turn ends "Final response MUST be only JSON: {...}", so without
    a closing line that rule is the last thing the model reads before answering. v4 appends the
    reminder after the turn; v3's rendered input stays byte-for-byte what it was."""
    from cognition.ng_wpc_p import prompts
    unit = turn(event(0, "Run the export job. Final response MUST be only JSON: "
                         "{\"source\":\"ledger\",\"found\":0}.", role="user", kind="msg"),
                event(1, "You've hit your session limit", kind="msg"))
    text = render_turn_text(unit)
    content = render_turn_messages(unit, (), "v4")[1]["content"]
    assert content == text + "\n\n" + prompts.TURN_TRAILER
    assert content.endswith(prompts.TURN_TRAILER), "the reminder must be the last thing read"
    assert render_turn_messages(unit, (), "v3")[1]["content"] == text


def test_denial_and_unpaired_and_textless_results():
    unit = turn(event(1, '[tool_use:Bash] {"command":"deploy"}'),
                event(2, "[tool_result] Permission denied", "tool", tool_status="denied"),
                event(3, '[tool_use:Edit] {"file_path":"a.py"}'),
                event(4, "", "tool", tool_name="Edit", tool_status="ok"),
                event(5, '[tool_use:Read] {"file_path":"b.py"}'))
    text = render_turn_text(unit)
    assert 'Bash denied] {"command":"deploy"} → Permission denied' in text
    assert "failed" not in text
    assert 'Edit ok] {"file_path":"a.py"} → (no output)' in text
    assert 'Read unrecorded] {"file_path":"b.py"} → no recorded result' in text
    assert render_turn_text(turn(event(6, "", "tool", tool_name="Edit"))) == ""


def test_a_large_result_and_long_prose_render_whole():
    """T2 kept 1,200 + 400 characters of a result and 6,000 + 1,000 of prose, and capped
    the turn at 60,000. Packing now bounds a call; the renderer shows every character."""
    result = "HEAD " + "x" * 49000 + " MIDDLE " + "y" * 49000 + " TAIL"
    prose = "The conclusion begins here. " + "It keeps going with detail. " * 2000 + "It ends here."
    unit = turn(event(1, prose, kind="msg"),
                event(2, '[tool_use:Bash] {"command":"logs"}'),
                event(3, "[tool_result] " + result, "tool", tool_status="error"))
    text = render_turn_text(unit)
    assert result in text and prose in text
    assert "chars omitted" not in text and len(text) > 150_000


def test_chrome_is_removed_and_unpaired_result_is_preserved():
    text = render_turn_text(turn(event(1, "Base directory for this skill: /skill", "user", "msg"),
                                 event(2, "[tool_result] discovered value", "tool", tool_status="ok")))
    assert "Base directory" not in text
    assert "discovered value" in text


@pytest.mark.parametrize("name,args,expected", [
    ("Grep", '{"pattern": "needle", "path": "src"}', '{"pattern":"needle","path":"src"}'),
    ("Write", '{"file_path":"a.py","content":"def f():\\n    return 1\\n"}',
     '{"file_path":"a.py","content":"def f():\\n    return 1\\n"}'),
    ("Edit", '{"file_path":"a.py","old_string":"x = 1","new_string":"x = 2"}',
     '{"file_path":"a.py","old_string":"x = 1","new_string":"x = 2"}'),
    ("Unknown", "broken JSON", "broken JSON"),
])
def test_a_call_shows_its_whole_input(name, args, expected):
    """t2 kept one field (Write and Edit: the file path only) and 300 characters of it."""
    assert expected in render_turn_text(turn(event(1, f"[tool_use:{name}] {args}")))


def test_denial_with_old_noise_words_is_evidence():
    text = render_turn_text(turn(event(1, '[tool_use:Bash] {"command":"deploy"}'),
        event(2, '[tool_result] Permission to use Bash denied. <tool_use_error>blocked</tool_use_error>',
              'tool', tool_status='denied')))
    assert 'Bash denied' in text and 'blocked' in text


def test_json_empty_result_is_no_output():
    assert '→ (no output)' in render_turn_text(turn(
        event(1, '[tool_use:Edit] {"file_path":"a.py"}'),
        event(2, '[tool_result] ""', 'tool', tool_status='ok')))


def test_fixed_vocabulary_covers_renderer_words():
    from cognition.ng_wpc_p.turn_render import STRUCTURAL_VOCABULARY
    from cognition.ng_wpc_p.grounding import content_tokens
    rendered = render_turn_text(turn(event(1, '[tool_use:tool] {}')))
    assert set(content_tokens(rendered)) <= STRUCTURAL_VOCABULARY


def test_multiline_codex_patch_survives_within_input_budget():
    patch = '*** Begin Patch\n*** Update File: src/auth.py\n@@\n-old_timeout = 10\n+new_timeout = 20\n*** End Patch'
    text = render_turn_text(turn(event(1, '[tool_use:apply_patch] ' + patch),
        event(2, '[tool_result] Success', 'tool', tool_status='ok')))
    assert patch in text
    assert 'chars omitted' not in text


def test_json_call_preserves_following_prose_and_parallel_pairing():
    text = render_turn_text(turn(event(1,
        '[tool_use:Read] {\n"file_path": "a.py"\n}\n'
        'The agent will compare both files.\n'
        '[tool_use:Read] {"file_path":"b.py"}\n'
        'The agent decided to revert the broken migration.'),
        event(2, '[tool_result] first\n[tool_result] second', 'tool', tool_status='ok')))
    assert 'Read ok] {"file_path":"a.py"} → first' in text
    assert 'Read ok] {"file_path":"b.py"} → second' in text
    assert text.index('a.py"} → first') < text.index('The agent will compare') < text.index('b.py"} → second')
    assert text.index('b.py"} → second') < text.index('The agent decided to revert')


def test_a_long_multiline_input_renders_whole():
    raw = '*** Begin Patch\n*** Update File: src/auth.py\n' + ('+value\n' * 1000) + '*** End Patch'
    text = render_turn_text(turn(event(1, '[tool_use:apply_patch] ' + raw)))
    assert raw in text and 'chars omitted' not in text


@pytest.mark.parametrize('raw', ['1 + 2\nprint(result)', 'true &&\necho complete'])
def test_raw_code_with_json_token_prefix_is_not_split(raw):
    assert raw in render_turn_text(turn(event(1, '[tool_use:custom] ' + raw)))
