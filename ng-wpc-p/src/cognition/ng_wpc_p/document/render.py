"""Rendering one document chunk into the model-facing text `prompts.doc-v1` describes.

The turn renderer (`turn_render.py`) has real work to do: pair tool calls with results, reduce
tool inputs to a primary field, preserve thinking, and fit three budget passes. A document
chunk needs none of that -- the paragraphs are already text, already ordered, and already
bounded by the packer. What is left is the LABEL, and the label is the contract: the model may
only cite `[para N]` numbers it was shown, and `model_io._bound_seqs` drops any it was not.

Stdlib-only.
"""
from __future__ import annotations

from typing import List, Sequence

from .. import prompts
from ..segment import ClaimUnit

#: Bumped when the rendered text for the SAME chunk changes. Folded into both the document and
#: the per-chunk artifact keys: the rendering is what the model saw and what the grounding gate
#: attests against, so a changed renderer must not serve claims cached under the old one.
# r2 honors an inline document's title when it has no existing file display name.
DOC_RENDER_VERSION = "r2"


def _document_name(unit: ClaimUnit) -> str:
    for event in unit.events:
        name = event.get("document")
        if name:
            return str(name)
    return "document"


def render_document_text(unit: ClaimUnit) -> str:
    """`[document] {name}` then one `[para N]` line per paragraph.

    Public and used on both sides, exactly as `model_io.span_text` is: this is the
    attestation window, so `core.process_document` grounds a claim against the same
    string the synthesizer put in the request. A renderer used on one side only would let a
    claim be attested by text the model never saw.
    """
    lines: List[str] = [f"[document] {_document_name(unit)}"]
    for event in unit.events:
        seq = event.get("seq")
        page = event.get("page")
        label = f"[para {seq} | page {page}]" if page is not None else f"[para {seq}]"
        lines.append(f"{label} {str(event.get('text') or '').strip()}")
    return "\n".join(lines)


def render_document_messages(unit: ClaimUnit, context: Sequence[str] = (),
                             prompt_version: str = prompts.DEFAULT_DOCUMENT_PROMPT_VERSION) -> List[dict]:
    """The system/user pair for one chunk.

    `context` is accepted and IGNORED, which is the honest shape rather than an omission: the
    `Synthesizer` protocol passes it, but a document chunk is a contiguous run of the source
    text and the neighbouring chunks are more of the same document -- not disambiguating
    material of a different kind, the way sibling spans of one turn are. Handing the model
    adjacent prose it may not claim from invites exactly the leakage the CONTEXT block in the
    unit path is carefully worded to prevent, and costs budget to do it.
    """
    source = render_document_text(unit)
    closing = prompts.trailer(prompt_version)
    if closing:
        source += "\n\n" + closing
    return [
        {"role": "system", "content": prompts.get_prompt(prompt_version)},
        {"role": "user", "content": source},
    ]
