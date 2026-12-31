"""Pack spans within a turn under a per-call token budget.

Preserve whole messages and tool call/result pairs when possible. Oversized
spans split by event, then by source boundaries, without dropping text."""
from __future__ import annotations

import re
from typing import Callable, List, Optional

from .segment import ClaimUnit

DEFAULT_PACK_TOKENS = 8000
#: The repo's one characters-per-token estimate (`document.estimate`, `ng_embedder.tokens`).
CHARS_PER_TOKEN = 3.5
#: In the claims-artifact key with the budget: a change to how a turn is packed changes what each
#: call sees and every node id, so cached claims must not be reused across it.
PACK_VERSION = "p1"

_CALL = re.compile(r"^\[tool_use:", re.MULTILINE)
_RESULT = re.compile(r"^\[tool_result\]", re.MULTILINE)


def budget_chars(pack_tokens: int) -> int:
    if isinstance(pack_tokens, bool) or not isinstance(pack_tokens, int) or pack_tokens < 1:
        raise ValueError("pack_tokens must be a positive integer")
    return int(pack_tokens * CHARS_PER_TOKEN)


def _calls(event: dict) -> int:
    if event.get("role") != "assistant":
        return 0
    calls = event.get("tool_calls")
    if isinstance(calls, list) and calls:
        return len(calls)
    return len(_CALL.findall(str(event.get("text") or "")))


def _results(event: dict) -> int:
    if event.get("role") == "assistant" or str(event.get("kind") or "").lower() not in ("tool", "error"):
        return 0
    results = event.get("tool_results")
    if isinstance(results, list) and results:
        return len(results)
    return max(1, len(_RESULT.findall(str(event.get("text") or ""))))


def spans(events: List[dict]) -> List[List[dict]]:
    """`events` (one segment unit's, in order) as the pieces packing must not split: a new span
    starts only when every call so far has had its result."""
    out: List[List[dict]] = []
    open_calls = 0
    for event in events:
        if not out or open_calls <= 0:
            out.append([event])
            open_calls = 0
        else:
            out[-1].append(event)
        open_calls += _calls(event) - _results(event)
    return out


def turns(units: List[ClaimUnit]) -> List[List[ClaimUnit]]:
    """Split at each user message so one call never mixes two turns."""
    out: List[List[ClaimUnit]] = []
    for unit in units:
        if not out or unit.kind == "user":
            out.append([])
        out[-1].append(unit)
    return out


def pack_units(units: List[ClaimUnit], *, granularity: str, pack_tokens: int,
               measure: Callable[[List[dict]], int], events: List[dict],
               exact_repeats: bool = False) -> List[ClaimUnit]:
    """`units` (one experience's segment units) as the units its model calls will see.

    `granularity="turn"` packs consecutive units of the turn together; any other granularity packs
    each unit on its own. `measure(events)` is the rendered size of those events as the
    synthesizer will show them. `events` is the experience's own list, whose positions label a
    slice's source span.
    """
    budget = budget_chars(pack_tokens)
    position = {id(event): index for index, event in enumerate(events)}
    groups = turns(units) if granularity == "turn" else [[unit] for unit in units]
    parts: List[ClaimUnit] = []
    for group in groups:
        current: List[dict] = []
        size = 0
        kind: Optional[str] = None

        def flush():
            nonlocal current, size
            if current:
                parts.append(ClaimUnit(kind="turn" if granularity == "turn" else kind or "assistant",
                                       events=current))
            current, size = [], 0

        def add(piece: List[dict], piece_size: int):
            nonlocal size
            if current and size + 1 + piece_size > budget:
                flush()
            current.extend(piece)
            size += piece_size + (1 if size else 0)

        for unit in group:
            kind = unit.kind
            whole = measure(unit.events)
            pieces = [(unit.events, whole)] if whole <= budget else [
                (piece, measure(piece)) for piece in spans(unit.events)]
            for piece, piece_size in pieces:
                if piece_size <= budget:
                    add(piece, piece_size)
                    continue
                for event in piece:
                    event_size = measure([event])
                    if event_size <= budget:
                        add([event], event_size)
                        continue
                    flush()
                    parts.extend(_slices(event, budget, position.get(id(event), 0), exact_repeats))
        flush()
    return parts


def _slices(event: dict, budget: int, index: int, exact_repeats: bool) -> List[ClaimUnit]:
    from .conversation import conversation_windows
    windows = conversation_windows([event], max_chars=budget, exact_repeats=exact_repeats)
    for window in windows:
        for span in window.source_spans:
            span["index"] = index
    return windows
