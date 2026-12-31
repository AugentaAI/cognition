"""Reversible encoding of exact adjacent sentence/line repeats in ONE event.

No normalization, semantic deduplication, cross-event reuse or model work.
Offsets count original Python characters, as conversation source spans do.
The original text stays authoritative; a literal and multiplicity reconstruct
every character in a repeated span, including Unicode and whitespace.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

EXACT_SOURCE_VERSION = "er1"
MIN_REPEAT_COPIES = 3
MIN_REPEAT_CHARS = 512
MAX_REPEAT_LITERAL_CHARS = 1024
MIN_SAVING_CHARS = 128
_BOUNDARY = re.compile(r"[.!?](?:[ \t]+|\r?\n)|\r?\n")
#: Where a slice of text may end, best first: a paragraph break, then a line
#: break or a sentence end, then any whitespace. Which of the middle two comes first depends on
#: what the text is. In PROSE a sentence end comes first, because hard-wrapped prose breaks lines
#: mid-sentence. In LINE-STRUCTURED text the line does: a tool's call or result (logs, code,
#: listings), which the caller says, and any text whose lines share a delimiter structure (a CSV,
#: TSV or pipe table, `_delimited`), so a ". " inside a quoted cell never splits a row.
#: Documents' oversized blocks are cut by the same rule (d3), so a long message and the same text
#: as a document are cut alike. A slice keeps every character, so the cut falls AFTER the break
#: and the next slice starts on text.
_PARAGRAPH = re.compile(r"\n[ \t]*\n\s*")
_SENTENCE = re.compile(r"[.!?]['\")\]]*(?:[ \t]+|\r?\n)")
_LINE = re.compile(r"\r?\n")
_SPACE = re.compile(r"\s+")
_PROSE_CUTS = (_PARAGRAPH, _SENTENCE, _LINE, _SPACE)
_LINE_CUTS = (_PARAGRAPH, _LINE, _SENTENCE, _SPACE)
_DELIMITERS = (",", "\t", "|", ";")


def _outside_quotes(line: str, delimiter: str) -> int:
    count, quoted = 0, False
    for char in line:
        if char == '"':
            quoted = not quoted
        elif char == delimiter and not quoted:
            count += 1
    return count


def _delimited(text: str, start: int, end: int) -> bool:
    """Whether the whole lines of `text[start:end]` are rows: at least three, and four in five of
    them carry the same nonzero count of one delimiter outside double quotes."""
    lines = [line for line in text[start:end].split("\n")[1:-1] if line.strip()]
    if len(lines) < 3:
        return False
    for delimiter in _DELIMITERS:
        counts = [_outside_quotes(line, delimiter) for line in lines]
        common = max(set(counts), key=counts.count)
        if common and 5 * counts.count(common) >= 4 * len(lines):
            return True
    return False


def boundary_end(text: str, start: int, end: int, *, lines_first: bool = False) -> int:
    """Where a slice of `text` that starts at `start` and may run to `end` should stop.

    `end` itself when the slice reaches the end of the text; otherwise the last break of the
    best kind in the slice's second half, and `end` when that half has none (a hard cut, as
    before). Always past `start`, so a caller's slicing loop terminates. `lines_first` says the
    text is line-structured whatever it looks like (a tool's output); delimited rows are
    detected either way.
    """
    if end >= len(text):
        return len(text)
    floor = start + (end - start) // 2
    cuts = _LINE_CUTS if lines_first or _delimited(text, start, end) else _PROSE_CUTS
    for pattern in cuts:
        cut = None
        for match in pattern.finditer(text, floor, end):
            cut = match.end()
        if cut is not None and cut > start:
            return cut
    return end

ENCODING_INSTRUCTION = (
    "=== EXACT SOURCE ENCODING er1 ===\n"
    "Literals below are original source text in order. An exact-repeat segment represents "
    "the stated number of adjacent, identical copies of its literal. Every original character "
    "is represented; nothing is omitted or summarized. Emit each distinct fact once, rather "
    "than one claim per identical copy. Offsets, copies and period are source encoding "
    "metadata, not facts asserted by the source. Preserve quantities stated INSIDE literals.\n"
)


@dataclass(frozen=True)
class SourceSegment:
    start: int
    end: int
    literal: str
    copies: int = 1

    def marker(self):
        return "[" + ("exact-repeat " if self.copies > 1 else "literal ") + json.dumps(
            # Constant-width offset labels do not gain characters when an
            # adaptive child starts later in the original event. The metadata
            # descriptors retain ordinary numeric offsets.
            {"start": f"{self.start:012d}", "end": f"{self.end:012d}", "copies": self.copies,
             "period": len(self.literal)}, separators=(",", ":")) + "] "

    def rendered_size(self):
        return len(self.marker()) + len(self.literal)


def _atoms(text):
    start = 0
    for boundary in _BOUNDARY.finditer(text):
        end = boundary.end()
        yield start, end, text[start:end]
        start = end
    if start < len(text):
        yield start, len(text), text[start:]


def encode_exact_source(text: str, *, offset: int = 0):
    """Return a contiguous exact partition, or None when no run earns its cost.

    Detection streams atoms with constant lookahead; only beneficial runs are
    retained. A repeated multi-sentence paragraph with nonidentical adjacent
    atoms is deliberately left raw. Tool/JSON text needs the same exact-match
    proof; no structure or argument is parsed away by this representation.
    """
    runs, previous, count = [], None, 0

    def finish():
        if previous is None:
            return
        start, end, literal = previous
        segment = SourceSegment(offset + start, offset + end, literal, count)
        length = end - start
        if (count >= MIN_REPEAT_COPIES and length >= MIN_REPEAT_CHARS
            and len(literal) <= MAX_REPEAT_LITERAL_CHARS
            and length - segment.rendered_size() >= MIN_SAVING_CHARS):
            runs.append(segment)

    for start, end, literal in _atoms(text):
        if previous is not None and literal == previous[2]:
            previous = (previous[0], end, literal)
            count += 1
        else:
            finish()
            previous, count = (start, end, literal), 1
    finish()
    if not runs:
        return None
    segments, start = [], offset
    for run in runs:
        if start < run.start:
            segments.append(SourceSegment(start, run.start, text[start - offset:run.start - offset]))
        segments.append(run)
        start = run.end
    if start < offset + len(text):
        segments.append(SourceSegment(start, offset + len(text), text[start - offset:]))
    return segments


def render_encoded_source(segments):
    return ENCODING_INSTRUCTION + "\n".join(segment.marker() + segment.literal for segment in segments)


def expand_exact_source(segments):
    """The inverse; useful for contract tests, never needed to widen grounding."""
    return "".join(segment.literal * segment.copies for segment in segments)


def slice_source_encoding(segments, *, start: int, end: int):
    """Recompute a child's exact encoding from original segment witnesses.

    Fresh offsets, whole-copy counts and partial literals partition ONLY the
    child. Keeping the exact period witness avoids a leading partial sentence
    being mistaken for one long unique atom when a failed window is split.
    No parent descriptor is reused with its former span or multiplicity.
    """
    child = []
    for segment in segments:
        left, right = max(start, segment.start), min(end, segment.end)
        if left >= right:
            continue
        period = len(segment.literal)
        offset = (left - segment.start) % period
        if offset:
            length = min(period - offset, right - left)
            child.append(SourceSegment(left, left + length, segment.literal[offset:offset + length]))
            left += length
        copies = (right - left) // period
        if copies:
            child.append(SourceSegment(left, left + copies * period, segment.literal, copies))
            left += copies * period
        if left < right:
            child.append(SourceSegment(left, right, segment.literal[:right - left]))
    return child


def source_chunks(text: str, *, max_chars: int, lines_first: bool = False):
    """Group one event by bounded encoded-source payload, keeping every offset.

    None asks the caller to use its original fixed raw windows. Very small
    budgets and oversized literals fall back rather than violate that bound.
    Each returned tuple is (start, end, segments), with raw primary text kept
    by the caller and original-event offsets throughout.
    """
    segments = encode_exact_source(text)
    budget = max_chars - len(ENCODING_INSTRUCTION)
    if segments is None or budget < 256:
        return None
    if any(segment.copies > 1 and segment.rendered_size() > budget for segment in segments):
        return None
    chunks, group, used = [], [], 0

    def flush():
        nonlocal group, used
        if group:
            chunks.append((group[0].start, group[-1].end, group))
            group, used = [], 0

    for segment in segments:
        if segment.copies > 1:
            cost = segment.rendered_size() + bool(group)
            if used + cost > budget:
                flush()
            group.append(segment)
            used += segment.rendered_size() + (1 if len(group) > 1 else 0)
            continue
        start = segment.start
        while start < segment.end:
            # Reserve the marker at the largest end offset, then make a raw
            # slice fit. No head/tail truncation and no discarded whitespace.
            overhead = (len(SourceSegment(start, segment.end, "").marker())
                        + len(str(budget)) - 1 + bool(group))
            room = budget - used - overhead
            if room <= 0:
                flush()
                continue
            end = min(segment.end, start + room)
            if end < segment.end:
                end = boundary_end(text, start, end, lines_first=lines_first)
            part = SourceSegment(start, end, text[start:end])
            group.append(part)
            used += part.rendered_size() + (1 if len(group) > 1 else 0)
            start = end
            if start < segment.end:
                flush()
    flush()
    return chunks


def encoding_metadata(segments):
    """Compact evidence descriptors, without another durable copy of literals."""
    return {"version": EXACT_SOURCE_VERSION, "segments": [
        {"start": segment.start, "end": segment.end, "copies": segment.copies,
         "period": len(segment.literal),
         "literal_sha256": hashlib.sha256(segment.literal.encode("utf-8")).hexdigest()}
        for segment in segments]}
