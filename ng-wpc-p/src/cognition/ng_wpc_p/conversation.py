"""Bounded source windows with original offsets and tool relationships.

Each character belongs to a primary slice. Related actions provide context.
A call-only message needs no window when its results include its full inputs.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace

from .segment import ClaimUnit
from .exact_source import (SourceSegment, boundary_end, encode_exact_source, render_encoded_source,
                           slice_source_encoding, source_chunks)
from .turn_render import _CALL

CONVERSATION_WINDOWS_VERSION = "cw8"
CALL_INPUT_CHARS = 1000
DEFAULT_WINDOW_CHARS = 6000
MAX_WINDOW_EVENTS = 64
MAX_RELATED_TOOLS = 64
CLAIMS_PER_WINDOW = 1_000_000
# A failed root gets at most 16 successful leaves / 31 total synthesis units.
# Each original slice retains its million-ordinal namespace; tree positions
# distinguish children without depending on completion order or earlier events.
MAX_SUBDIVISION_DEPTH = 4
MIN_SUBWINDOW_CHARS = 256
ADJACENT_CONTEXT_CHARS = 128
SUBWINDOW_ORDINAL_SLOTS = 2 ** (MAX_SUBDIVISION_DEPTH + 1) - 1
CLAIMS_PER_SUBWINDOW = CLAIMS_PER_WINDOW // SUBWINDOW_ORDINAL_SLOTS


def conversation_cache_granularity(synthesizer):
    """Cache identity includes the actual source representation capability, and which steps
    `core.process_experience` lets reach the windows (`source_filter`)."""
    from .exact_source import EXACT_SOURCE_VERSION
    from .source_filter import SOURCE_FILTER_VERSION
    mode = EXACT_SOURCE_VERSION if getattr(synthesizer, "supports_exact_source_encoding", False) is True else "raw"
    return f"window:{CONVERSATION_WINDOWS_VERSION}:{mode}:{SOURCE_FILTER_VERSION}"


@dataclass
class ConversationWindow(ClaimUnit):
    extraction_formation: str = field(default="window", kw_only=True, repr=False, compare=False)
    window_index: int = 0
    slice_index: int = 0
    source_spans: list[dict] = field(default_factory=list)
    related: list[dict] = field(default_factory=list)
    lossless: bool = True
    subdivision_depth: int = 0
    subdivision_index: int = 0
    context_events: list[dict] = field(default_factory=list)
    context_spans: list[dict] = field(default_factory=list)
    exact_repeats: bool = False
    encoded_segments: list[SourceSegment] | None = None


def subdivide_window(unit: ConversationWindow):
    """Partition primary source, showing bounded adjacent source as reference.

    The children partition the parent's exact character span. Structural tool
    references remain reference-only and each child's labels keep absolute
    offsets into the original event. Nearby sentence/newline boundaries avoid
    cutting a condition away from its outcome where possible; 128 characters
    on each side remain shown/attested with explicit context spans. None means the fixed recovery budget is
    exhausted; callers must propagate the original synthesis failure.
    """
    if unit.subdivision_depth >= MAX_SUBDIVISION_DEPTH or len(unit.events) != 1:
        return None
    text = str(unit.events[0].get("text") or "")
    midpoint = len(text) // 2
    if midpoint < MIN_SUBWINDOW_CHARS:
        return None
    low = max(MIN_SUBWINDOW_CHARS, midpoint - len(text) // 8)
    high = min(len(text) - MIN_SUBWINDOW_CHARS, midpoint + len(text) // 8)
    span = unit.source_spans[0]
    # Preserve complete copies at an encoded run boundary before considering
    # ordinary sentence/whitespace cuts. A split through a repeat's literal
    # would need another displayed fragment and consume extra prompt budget.
    encoded_boundaries = []
    for segment in unit.encoded_segments or ():
        start, end = segment.start - span["start"], segment.end - span["start"]
        encoded_boundaries.extend(offset for offset in (start, end) if low <= offset <= high)
        if segment.copies > 1 and start <= midpoint <= end:
            period = len(segment.literal)
            preceding = start + ((midpoint - start) // period) * period
            encoded_boundaries.extend(offset for offset in (preceding, preceding + period)
                                      if low <= offset <= high and start <= offset <= end)
    if encoded_boundaries:
        midpoint = min(encoded_boundaries, key=lambda offset: (abs(offset - midpoint), offset))
    else:
        # Prefer complete sentences/lines, then whitespace, then a character cut.
        for pattern in (r"(?:[.!?]\s+|\n+)", r"\s+"):
            boundaries = [match.end() for match in re.finditer(pattern, text)
                          if low <= match.end() <= high]
            if boundaries:
                midpoint = min(boundaries, key=lambda offset: (abs(offset - midpoint), offset))
                break
    before = next((str(event.get("text") or "") for event, context_span
                   in zip(unit.context_events, unit.context_spans)
                   if context_span["end"] == span["start"]), "")
    after = next((str(event.get("text") or "") for event, context_span
                  in zip(unit.context_events, unit.context_spans)
                  if context_span["start"] == span["end"]), "")
    shown = before + text + after
    shown_start = span["start"] - len(before)
    children = []
    for side, (start, end) in enumerate(((0, midpoint), (midpoint, len(text)))):
        primary_start, primary_end = len(before) + start, len(before) + end
        context_events, context_spans = [], []
        for left, right in ((max(0, primary_start - ADJACENT_CONTEXT_CHARS), primary_start),
                            (primary_end, min(len(shown), primary_end + ADJACENT_CONTEXT_CHARS))):
            if right > left:
                context_events.append({**unit.events[0], "text": shown[left:right]})
                context_spans.append({**span, "start": shown_start + left,
                                      "end": shown_start + right, "context": True})
        children.append(replace(unit,
            extraction_formation="window",
            events=[{**unit.events[0], "text": text[start:end]}],
            source_spans=[{**span, "start": span["start"] + start, "end": span["start"] + end}],
            subdivision_depth=unit.subdivision_depth + 1,
            subdivision_index=unit.subdivision_index * 2 + side + 1,
            context_events=context_events, context_spans=context_spans,
            # Parent segments contain different offsets/multiplicities. Never
            # inherit them, even if a raw split cuts through a repeated literal.
            encoded_segments=(slice_source_encoding(unit.encoded_segments,
                                 start=span["start"] + start, end=span["start"] + end)
                              if unit.encoded_segments is not None else
                              encode_exact_source(text[start:end], offset=span["start"] + start)
                              if unit.exact_repeats else None)))
    return children


def _tool(event):
    return bool(event.get("tool_call_id") or event.get("tool_calls")
                or event.get("tool_results")
                or event.get("tool_name") or event.get("kind") in ("tool", "error")
                or "[tool_use:" in str(event.get("text") or "")
                or "[tool_result]" in str(event.get("text") or ""))


def _relationship(event):
    row = {key: event[key] for key in ("seq", "role", "tool_name", "tool_call_id", "tool_status")
           if event.get(key) is not None}
    calls = event.get("tool_calls")
    if isinstance(calls, list):
        row["tool_calls"] = [{"id": call.get("id"),
                              "name": call["function"].get("name") if isinstance(call.get("function"), dict) else None}
                             for call in calls[:MAX_RELATED_TOOLS] if isinstance(call, dict)]
        if len(calls) > MAX_RELATED_TOOLS:
            row["tool_calls_total"] = len(calls)
    results = event.get("tool_results")
    if isinstance(results, list):
        row["tool_results"] = [{"tool_call_id": result.get("tool_call_id")}
                               for result in results[:MAX_RELATED_TOOLS] if isinstance(result, dict)]
        if len(results) > MAX_RELATED_TOOLS:
            row["tool_results_total"] = len(results)
    return row


def _input_text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _call_inputs(event):
    """`({call id: (tool name, input)}, call_only)` for the calls an assistant event's text spells.

    Three spellings reach a window: native OpenAI messages append `[tool_use:Name | id:ID]
    arguments` to the content, native Anthropic messages are their content blocks as JSON, and a
    capture event carries one `[tool_use:Name] input` beside a scalar `tool_call_id`. `call_only`
    means the calls are the whole text: no content before them, no thinking block, nothing after
    an input."""
    if event.get("role") != "assistant":
        return {}, False
    text = str(event.get("text") or "").strip()
    if text.startswith("[{"):
        try:
            blocks = json.loads(text)
        except ValueError:
            blocks = None
        if isinstance(blocks, list) and all(isinstance(block, dict) for block in blocks):
            inputs = {block["id"]: (str(block.get("name") or ""), block.get("input"))
                      for block in blocks if block.get("type") == "tool_use" and isinstance(block.get("id"), str)}
            return inputs, bool(inputs) and len(inputs) == len(blocks)
    calls = list(_CALL.finditer(text))
    inputs, call_only = {}, bool(calls) and not text[:calls[0].start()].strip()
    for index, match in enumerate(calls):
        name, _, rest = match[1].partition("|")
        call_id = rest.strip().removeprefix("id:").strip() or (
            event.get("tool_call_id") if len(calls) == 1 else None)
        raw = text[match.end():calls[index + 1].start() if index + 1 < len(calls) else len(text)].strip()
        try:
            value, consumed = json.JSONDecoder().raw_decode(raw)
        except ValueError:
            value = raw               # a custom tool's raw input, such as Codex's apply_patch
        else:
            if raw[consumed:].strip():  # text after the input, as turn_render reads it
                value, call_only = raw, False
        if call_id:
            inputs[call_id] = (name.strip(), value)
        else:
            call_only = False
    return inputs, call_only


#: The field that names what a call acted on, shown to its result windows when the whole input is
#: over `CALL_INPUT_CHARS`. Reference only: such a call keeps its own window, whole.
_PRIMARY_FIELD = {"Bash": "command", "Read": "file_path", "Edit": "file_path", "Write": "file_path",
                  "NotebookEdit": "file_path", "Glob": "pattern", "WebFetch": "url",
                  "Agent": "description", "Skill": "skill"}


def _primary(name: str, raw: str) -> str:
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return raw
    if isinstance(value, dict):
        if name == "Grep":
            return " ".join(str(value[k]) for k in ("pattern", "path") if k in value)
        key = _PRIMARY_FIELD.get(name)
        if key and key in value:
            return str(value[key])
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _shown_input(name, value):
    """`(arguments, whole)`: the input itself when it fits `CALL_INPUT_CHARS`, else its primary
    field cut to that size."""
    if len(_input_text(value)) <= CALL_INPUT_CHARS:
        return value, True
    preview = _primary(name, _input_text(value))
    return (preview if len(preview) <= CALL_INPUT_CHARS else preview[:CALL_INPUT_CHARS - 1] + "…"), False


def _call_ids(event):
    """All native tool IDs, independent of the bounded reference renderer."""
    ids = []
    if event.get("tool_call_id"):
        ids.append(event["tool_call_id"])
    for call in event.get("tool_calls") or []:
        if isinstance(call, dict) and call.get("id"):
            ids.append(call["id"])
    for result in event.get("tool_results") or []:
        if isinstance(result, dict) and result.get("tool_call_id"):
            ids.append(result["tool_call_id"])
    return ids


def conversation_windows(events: list[dict], *, max_chars: int = DEFAULT_WINDOW_CHARS,
                         exact_repeats: bool = False):
    """Slice each event independently, preserving existing windows on append.

    Primary text offsets refer to the original event, including whitespace.
    Node ordinals depend only on this event's slices; a resent tool
    group keeps its IDs when earlier history is absent. Tool references contain structural fields
    from earlier calls and this event, plus each call's input (`CALL_INPUT_CHARS`); every
    argument/result body is otherwise a primary slice exactly once. A call-only message whose
    inputs are all shown whole, and whose calls are all answered later in `events`, has no window:
    appending its results to a request removes it, and its id space stays owned
    (`core.process_experience`), so what an earlier request took from it is retracted.
    """
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("conversation window size must be a positive integer")
    answered_at = {}
    for original_index, event in enumerate(events):
        if isinstance(event, dict) and event.get("role") != "assistant":
            for call_id in _call_ids(event):
                answered_at[call_id] = original_index
    windows, prior_calls, source_seqs = [], {}, set()
    for original_index, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        seq = event.get("seq")
        if type(seq) is int:
            if seq in source_seqs:
                raise ValueError("conversation source seq values must be unique")
            source_seqs.add(seq)
        inputs, call_only = _call_inputs(event)
        shown = {call_id: _shown_input(name, value) for call_id, (name, value) in inputs.items()}
        own_ids = set(_call_ids(event))
        skipped = (call_only and bool(own_ids) and set(shown) == own_ids
                   and all(shown[call_id][1] and answered_at.get(call_id, -1) > original_index
                           for call_id in own_ids))
        if skipped:
            _remember_calls(prior_calls, event, shown)
            continue
        related = []
        for call_id in _call_ids(event):
            reference = prior_calls.get(call_id)
            if reference is not None and reference not in related:
                related.append(reference)
                if len(related) == MAX_RELATED_TOOLS - 1:
                    break
        if _tool(event):
            related.append(_relationship(event))
        text = str(event.get("text") or "")
        # A tool's call or result is logs, code or a listing: cut it between lines.
        lines_first = _tool(event)
        chunks = (source_chunks(text, max_chars=max_chars, lines_first=lines_first)
                  if exact_repeats else None)
        if chunks is None:
            chunks, start = [], 0
            while True:
                end = boundary_end(text, start, start + max_chars, lines_first=lines_first)
                chunks.append((start, end, None))
                if end >= len(text):
                    break
                start = end
        for slice_index, (start, end, segments) in enumerate(chunks):
            span = {"index": original_index, "seq": event.get("seq"),
                    "start": start, "end": end,
                    **({"tool_call_id": event["tool_call_id"]}
                       if event.get("tool_call_id") else {})}
            windows.append(ConversationWindow(kind="turn", events=[{**event, "text": text[start:end]}],
                                               window_index=len(windows), slice_index=slice_index, source_spans=[span],
                                               related=related, exact_repeats=exact_repeats,
                                               encoded_segments=segments))
        _remember_calls(prior_calls, event, shown)
    return windows


def _remember_calls(prior_calls, event, shown):
    """Store a small per-ID call reference, not a truncated list of sibling
    calls. Even the 100th parallel result can find its original assistant."""
    calls = event.get("tool_calls") or []
    for call in calls:
        if isinstance(call, dict) and call.get("id"):
            function = call.get("function")
            prior_calls[call["id"]] = {
                "seq": event.get("seq"), "role": event.get("role"),
                "tool_call_id": call["id"],
                "tool_name": function.get("name") if isinstance(function, dict) else None,
                **({"arguments": shown[call["id"]][0]} if call["id"] in shown else {}),
            }
    # Capture integrations also represent a single call with scalar fields.
    if event.get("role") == "assistant" and event.get("tool_call_id"):
        prior_calls[event["tool_call_id"]] = {
            **_relationship(event),
            **({"arguments": shown[event["tool_call_id"]][0]} if event["tool_call_id"] in shown else {})}


def render_window_text(unit: ConversationWindow) -> str:
    """Actual source bytes, with slice labels; never the compact turn renderer."""
    lines = []
    if unit.related:
        lines.append("=== RELATED TOOL STRUCTURE (reference only; source text follows) ===\n"
                     + json.dumps(unit.related, ensure_ascii=False, separators=(",", ":")))
    for event, span in zip(unit.events, unit.source_spans):
        label = {"seq": event.get("seq"), "role": event.get("role"),
                 "index": span["index"], "slice": [span["start"], span["end"]]}
        for key in ("tool_name", "tool_call_id", "tool_status"):
            if event.get(key) is not None:
                label[key] = event[key]
        source = (render_encoded_source(unit.encoded_segments) if unit.encoded_segments is not None
                  else str(event.get("text") or ""))
        lines.append("[source " + json.dumps(label, ensure_ascii=False, separators=(",", ":"))
                     + "] " + source)
    for event, span in zip(unit.context_events, unit.context_spans):
        label = {"seq": event.get("seq"), "role": event.get("role"), "index": span["index"],
                 "slice": [span["start"], span["end"]]}
        lines.append("[adjacent source context " + json.dumps(label, ensure_ascii=False, separators=(",", ":"))
                     + "] " + str(event.get("text") or ""))
    return "\n".join(lines)


def window_literal_evidence(unit: ConversationWindow) -> str:
    """Only shown source literals, excluding codec labels, counts and offsets.

    Do not expand repeated copies or add unseen parent text to attestation.
    Adjacent context is shown raw and contributes exactly those characters.
    Structural tool names use the existing structural/actor vocabulary gate.
    A call's `arguments` are shown in the related structure, so they attest too.
    """
    primary = ([segment.literal for segment in unit.encoded_segments]
               if unit.encoded_segments is not None
               else [str(event.get("text") or "") for event in unit.events])
    return "\n".join(primary + [str(event.get("text") or "") for event in unit.context_events]
                     + [_input_text(row["arguments"]) for row in unit.related if "arguments" in row])
