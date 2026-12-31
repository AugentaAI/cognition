"""Deterministic document segmentation: text -> paragraphs -> chunks.

The trajectory path segments on event STRUCTURE (role, kind, tool pairing). A document has
none of that, so the boundary here is the blank line -- the one separator every format in v1
already agrees on, and one a producer cannot get subtly wrong. Two levels:

    PARAGRAPH  a blank-line-separated block. Carries a 1-based `seq` over the whole document,
               which is what lets everything downstream stay unchanged: `ClaimUnit.seqs`,
               `model_io._bound_seqs` (cites intersected with what the model was shown),
               `validate`'s non-empty `source_seqs` contract, and `frame.provenance.source_seqs`
               all read integer seqs and do not care that these count paragraphs rather than
               steps.
    CHUNK      consecutive paragraphs packed under a character budget -- one LLM call each,
               one `ClaimUnit(kind="document")`.

NOTHING IS DROPPED (d2). A block over the chunk budget -- a CSV, a JSON or log file, a
dense PDF page, none of which have blank lines -- is split at line boundaries into paragraphs of
its own, and a single line over the budget is wrapped at its last space. d1 instead cut such a
block to its head and tail, silently: a 25 MiB CSV became one ~6,000-char chunk and reported
`truncated: false`.

Both are pure functions of the decoded text, computed BEFORE any model call, which is what
makes a document's id space deterministic and therefore replayable (see `core.process_document`
on supersession).

Stdlib-only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple
from ..prompts import DEFAULT_DOCUMENT_PROMPT_VERSION

from ..segment import ClaimUnit

#: Bumped when a boundary rule changes. Folded into the document artifact key, so re-chunked
#: text re-synthesizes instead of serving claims whose `source_seqs` point at paragraphs that
#: no longer have those numbers.
#: d3: an oversized block is cut by `exact_source.boundary_end`: prose at a sentence end
#: before a line break, delimited rows (CSV, TSV) between lines, never mid-row.
DOC_SEGMENTATION_VERSION = "d3"

DEFAULT_CHUNK_CHARS = 3000

SINGLE_CALL_CHARS = 6000

DEFAULT_CONCURRENCY = 32


def subdivide_chunk(unit: ClaimUnit) -> Optional[Tuple[ClaimUnit, ClaimUnit]]:
    """Losslessly bisect a failed chunk, retaining the original paragraph labels.

    Prefer paragraph boundaries. A single dense paragraph is cut near its middle,
    at whitespace when available. Both slices retain its label and page; their
    separate attestation windows prevent either answer grounding in the other.
    The caller bounds recovery depth, and tiny spans retain the original failure.
    """
    lengths = [len(str(event.get("text") or "")) for event in unit.events]
    total = sum(lengths)
    if total <= 512:
        return None
    if len(unit.events) > 1:
        cumulative = 0
        boundaries = []
        for index, length in enumerate(lengths[:-1], 1):
            cumulative += length
            boundaries.append((abs(total / 2 - cumulative), index))
        cut = min(boundaries)[1]
        return (ClaimUnit(kind=unit.kind, events=unit.events[:cut]),
                ClaimUnit(kind=unit.kind, events=unit.events[cut:]))
    text = str(unit.events[0].get("text") or "")
    middle = len(text) // 2
    spaces = [match.start() for match in re.finditer(r"\s", text)
              if len(text) // 4 <= match.start() <= 3 * len(text) // 4]
    cut = min(spaces, key=lambda position: abs(position - middle)) if spaces else middle
    event = unit.events[0]
    return (ClaimUnit(kind=unit.kind, events=[{**event, "text": text[:cut]}]),
            ClaimUnit(kind=unit.kind, events=[{**event, "text": text[cut:]}]))

#: A paragraph with no letter or digit (a rule of dashes, a lone bullet) carries nothing to
#: claim and would only spend a seq number. ANY script's letters and digits: d1 tested ASCII
#: only, so a paragraph written wholly in, say, Japanese or Greek was dropped as "no content".
_HAS_CONTENT = re.compile(r"[^\W_]")
_BLANK_LINE_SPLIT = re.compile(r"\n\s*\n")
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)
_EXCESS_NEWLINES = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class Paragraph:
    seq: int
    text: str
    page: Optional[int] = None


def normalize_text(text: str) -> str:
    """Line endings, trailing spaces and runs of blank lines, made uniform.

    Deliberately NOT a content transform: no unicode normalization, no quote folding, no case
    changes. The prompt tells the model to copy names, ids, paths and values exactly as
    written, and the grounding gate attests a claim against this text -- so anything that
    rewrote characters here would make both of those lie about the document.
    """
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    unified = _TRAILING_SPACE.sub("", unified)
    return _EXCESS_NEWLINES.sub("\n\n", unified).strip()


def _blocks(text: str) -> List[str]:
    return [block.strip() for block in _BLANK_LINE_SPLIT.split(normalize_text(text))]


def split_oversized(block: str, limit: int) -> List[str]:
    """`block` as consecutive pieces of at most `limit` chars, each cut at the best break in its
    second half (`exact_source.boundary_end`, the rule the conversation renderer’s windows and packed capture
    follow): a sentence end before a line break in prose, a line break first in delimited rows
    such as a CSV, then whitespace, and at `limit` itself only where
    none exists (minified JSON, an unspaced script). The whitespace a cut lands on is the only
    thing it removes. A block already within the limit comes back unchanged, which keeps every
    chunk of an ordinary document byte-identical to d2's.
    """
    if limit <= 0:
        raise ValueError("limit must be positive")
    if len(block) <= limit:
        return [block]
    from ..exact_source import boundary_end
    pieces: List[str] = []
    start = 0
    while start < len(block):
        end = boundary_end(block, start, start + limit)
        piece = block[start:end].strip()
        if piece:
            pieces.append(piece)
        start = end
    return pieces


def split_paragraphs(text: str, *, pages: Optional[List[str]] = None,
                     max_chars: int = DEFAULT_CHUNK_CHARS) -> List[Paragraph]:
    """Paragraphs of at most `max_chars`, numbered 1..N over the whole document.

    With `pages`, each paragraph is attributed to the page it came from and a paragraph never
    spans a page boundary -- a page break is a hard separator even without a blank line, since
    a sentence continuing across pages is far rarer than a heading abutting one. A block over
    `max_chars` becomes several paragraphs (`split_oversized`), each keeping its page.

    Numbering is CONTIGUOUS over kept paragraphs rather than over source blocks: the seqs the
    model is shown are the seqs it may cite, so a gap would be an invitation to cite a
    paragraph that was never rendered.
    """
    kept: List[Paragraph] = []
    sources = [(block, None) for block in _blocks(text)] if pages is None else [
        (block, index + 1) for index, page in enumerate(pages) for block in _blocks(page)
    ]
    for block, page in sources:
        for piece in split_oversized(block, max_chars) if block else ():
            if _HAS_CONTENT.search(piece):
                kept.append(Paragraph(seq=len(kept) + 1, text=piece, page=page))
    return kept


def pack_chunks(paragraphs: List[Paragraph], *, chunk_chars: int = DEFAULT_CHUNK_CHARS,
                ts: str, modality: str = "doc", document: str = "") -> List[ClaimUnit]:
    """Consecutive paragraphs greedily packed into `ClaimUnit`s under `chunk_chars`.

    Greedy and order-preserving, so the packing is a pure function of the paragraph list: the
    same document always produces the same chunks, which is what the per-chunk artifact cache
    keys on.

    Every paragraph must already fit the budget -- `split_paragraphs` with the same `max_chars`
    guarantees it, and `segment_text` is the one call that keeps the two in step. A paragraph over
    the budget is a caller bug and raises: d1 quietly cut it to its head and tail instead, which is
    how whole files lost everything but their first and last few thousand characters.

    Each paragraph becomes a pseudo-event carrying the `seq` the rest of the pipeline reads. The
    `ts` is the document's (one timestamp for every node it produces), the `modality` is the
    decoder's verdict, and `document` is the name the renderer puts on the header line.
    """
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be positive")

    units: List[ClaimUnit] = []
    current: List[dict] = []
    size = 0
    for paragraph in paragraphs:
        text = paragraph.text
        if len(text) > chunk_chars:
            raise ValueError(f"paragraph {paragraph.seq} is {len(text)} chars, over the {chunk_chars}-char "
                             f"chunk budget; split it with split_paragraphs(max_chars=chunk_chars)")
        event = {"seq": paragraph.seq, "text": text, "kind": "paragraph", "ts": ts,
                 "modality": modality, "document": document}
        if paragraph.page is not None:
            event["page"] = paragraph.page
        # +2 for the blank line the renderer puts between paragraphs.
        if current and size + len(text) + 2 > chunk_chars:
            units.append(ClaimUnit(kind="document", events=current))
            current, size = [], 0
        current.append(event)
        size += len(text) + 2
    if current:
        units.append(ClaimUnit(kind="document", events=current))
    return units


def segment_text(text: str, *, pages: Optional[List[str]] = None,
                 chunk_chars: int = DEFAULT_CHUNK_CHARS, ts: str, modality: str = "doc",
                 document: str = "", single_call_chars: int = 0, whole_input_tokens: int = 0,
                 prompt_version: str = DEFAULT_DOCUMENT_PROMPT_VERSION) -> Tuple[List[Paragraph], List[ClaimUnit]]:
    """`(paragraphs, chunks)` for decoded text -- THE segmentation, shared by processing and the
    pre-processing estimate, so the model calls an estimate counts are the ones processing makes.

    ``single_call_chars`` (0, the library default, is off): a document whose paragraphs pack into
    one chunk of that size stays one call (`SINGLE_CALL_CHARS`). Decided on the packed result
    rather than the raw length, because decoded text still carries the CRLFs, trailing spaces and
    page joins that normalization removes, and packing adds a separator per paragraph. Only a text
    of at most twice that size is tried, so a large file is never segmented twice."""
    from .render import render_document_messages
    from ..input_budget import prompt_token_bound

    def fits(units):
        return not whole_input_tokens or all(prompt_token_bound(
            render_document_messages(unit, (), prompt_version), unit.seqs) <= whole_input_tokens
            for unit in units)

    if whole_input_tokens < 0:
        raise ValueError("document input budget must be non-negative")
    if whole_input_tokens:
        # Measure the actual model-facing prompt, including paragraph/page labels and
        # separators. Keep the document's original paragraph boundaries when it fits.
        # The UTF-8 byte bound also reserves schema, chat framing and repair text.
        whole = split_paragraphs(text, pages=pages, max_chars=max(1, len(text),
                                 *(len(page) for page in (pages or []))))
        if whole:
            size = sum(len(paragraph.text) + 2 for paragraph in whole)
            units = pack_chunks(whole, chunk_chars=size, ts=ts, modality=modality, document=document)
            if fits(units):
                return whole, units
    if single_call_chars > chunk_chars and len(text) <= 2 * single_call_chars:
        whole = split_paragraphs(text, pages=pages, max_chars=single_call_chars)
        units = pack_chunks(whole, chunk_chars=single_call_chars, ts=ts, modality=modality,
                            document=document)
        if len(units) <= 1 and fits(units):
            return whole, units
    while True:
        paragraphs = split_paragraphs(text, pages=pages, max_chars=chunk_chars)
        units = pack_chunks(paragraphs, chunk_chars=chunk_chars, ts=ts, modality=modality,
                            document=document)
        if fits(units):
            return paragraphs, units
        if chunk_chars <= 1:
            raise ValueError("document input budget cannot accommodate source and its prompt")
        chunk_chars = max(1, chunk_chars // 2)
