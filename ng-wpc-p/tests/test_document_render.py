"""The chunk rendering: the labels are the contract the doc-v1 prompt describes."""
from cognition.ng_wpc_p import prompts
from cognition.ng_wpc_p.document.render import (DOC_RENDER_VERSION, render_document_messages,
                                                render_document_text)
from cognition.ng_wpc_p.document.segment import pack_chunks, split_paragraphs

TS = "2026-09-20T10:00:00Z"


def _unit(text, *, pages=None, document="notes.md"):
    return pack_chunks(split_paragraphs(text, pages=pages), ts=TS, document=document)[0]


def test_the_header_names_the_document():
    assert render_document_text(_unit("a paragraph")).splitlines()[0] == "[document] notes.md"


def test_one_labelled_line_per_paragraph():
    lines = render_document_text(_unit("first para\n\nsecond para")).splitlines()
    assert lines[1] == "[para 1] first para"
    assert lines[2] == "[para 2] second para"


def test_pages_are_labelled_when_the_format_has_them():
    unit = _unit("", pages=["from one", "from two"])
    lines = render_document_text(unit).splitlines()
    assert lines[1] == "[para 1 | page 1] from one"
    assert lines[2] == "[para 2 | page 2] from two"


def test_every_label_the_model_may_cite_is_shown():
    """`model_io._bound_seqs` drops a cite the unit does not contain, so a seq that exists on
    the unit but never reaches the rendering would be silently uncitable."""
    unit = _unit("\n\n".join(f"paragraph {i}" for i in range(5)))
    rendered = render_document_text(unit)
    assert all(f"[para {seq}]" in rendered for seq in unit.seqs)


def test_a_document_with_no_name_still_renders():
    assert render_document_text(_unit("a paragraph", document="")).startswith("[document] document")


def test_messages_are_the_prompt_and_the_chunk():
    messages = render_document_messages(_unit("a paragraph"), (), "doc-v1")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == prompts.get_prompt("doc-v1")
    assert messages[1]["content"] == render_document_text(_unit("a paragraph"))


def test_context_is_accepted_and_ignored():
    """Neighbouring chunks are more of the same document, not disambiguating material -- handing
    them over invites claims about text outside the span, which is what the unit path's CONTEXT
    block is carefully worded to prevent."""
    unit = _unit("a paragraph")
    assert render_document_messages(unit, ("other chunk text",), "doc-v1") == \
        render_document_messages(unit, (), "doc-v1")


def test_the_render_version_is_declared():
    assert DOC_RENDER_VERSION
