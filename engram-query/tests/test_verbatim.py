"""Restore identifiers in synthetic answers while preserving prose punctuation."""
import pytest

from cognition.engram_query.verbatim import TYPOGRAPHIC_DASHES, restore_identifiers

CONTEXT = (
    "Text: The display moved from panel-green-left-01 to panel-blue-left-01.\n"
    "Text: The second display moved to panel-blue-right-02.\n"
    "Text: It passed a read/write check.")
ANSWER_WITH_PROSE_DASH = (
    "The display is **panel‑blue‑left‑01**. It moved from panel‑green‑left‑01 after "
    "the test — everything worked.")
ANSWER_SECOND_RUN = "The second display uses panel‑blue‑right‑02."


def test_an_answer_gets_its_identifiers_back_and_keeps_its_prose_dash():
    fixed = restore_identifiers(ANSWER_WITH_PROSE_DASH, CONTEXT)
    assert "**panel-blue-left-01**" in fixed
    assert "from panel-green-left-01 after" in fixed
    assert "test — everything" in fixed
    assert [c for c in fixed if c in TYPOGRAPHIC_DASHES] == ["—"]


def test_the_second_answer_is_restored():
    assert "panel-blue-right-02." in restore_identifiers(ANSWER_SECOND_RUN, CONTEXT)


@pytest.mark.parametrize("dash", list(TYPOGRAPHIC_DASHES))
def test_every_substituted_dash_is_restored(dash):
    answer = f"target panel{dash}green{dash}left{dash}01."
    assert restore_identifiers(answer, CONTEXT) == "target panel-green-left-01."


def test_an_unspaced_prose_dash_is_not_an_identifier():
    assert restore_identifiers("the test ended—everything worked", CONTEXT) == \
        "the test ended—everything worked"


def test_a_hyphenation_the_notes_never_used_is_left_alone():
    # The notes say `read/write`, so the model's `read‑write` is its own word, not a copy.
    assert restore_identifiers("a read‑write smoke test", CONTEXT) == "a read‑write smoke test"


def test_the_identifier_is_restored_and_the_models_own_suffix_is_not():
    assert restore_identifiers("the panel‑blue‑left‑01‑based setup", CONTEXT) \
        == "the panel-blue-left-01‑based setup"


def test_a_run_mixing_ascii_and_typographic_hyphens_is_restored():
    assert restore_identifiers("panel-blue‑left-01", CONTEXT) == "panel-blue-left-01"


def test_windows_share_a_segment_so_two_spellings_restore_one_run():
    # Neither half alone would make `api‑v2‑beta` pasteable; each dash sits in a spelling the
    # context holds (`api-v2`, `v2-beta`), so both come back.
    assert restore_identifiers("api‑v2‑beta", "Text: api-v2 ships; v2-beta is next") \
        == "api-v2-beta"


def test_flags_and_dotted_hosts_are_restored():
    context = "Text: run with --dry-run first against api.zone-x.example.com."
    assert restore_identifiers("pass ‑‑dry‑run to api.zone‑x.example.com.", context) \
        == "pass --dry-run to api.zone-x.example.com."


def test_a_spelling_must_occur_as_a_token_not_inside_a_longer_word():
    assert restore_identifiers("x‑y", "Text: max-yield") == "x‑y"


def test_a_note_that_itself_wrote_the_typographic_dash_keeps_it():
    assert restore_identifiers("zone‑a is live", "Text: zone‑a is live") == "zone‑a is live"


def test_an_answer_without_a_typographic_dash_is_returned_untouched():
    answer = "The display uses panel-blue-left-01."
    assert restore_identifiers(answer, CONTEXT) is answer
