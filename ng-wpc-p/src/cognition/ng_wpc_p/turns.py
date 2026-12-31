"""Full-turn extraction units, retaining the selected renderer and prompt."""
from __future__ import annotations

from .conversation import ConversationWindow, _relationship, _tool
from .segment import ClaimUnit, _unit_kind, segment_events
from .input_budget import prompt_token_bound
from .prompts import DEFAULT_PROMPT_VERSION

# A different input grouping must never reuse claims extracted from individual spans.
TURN_FORMATION_VERSION = "ft3"


def agent_turns(events: list[dict], *, windowed: bool = False) -> list[ClaimUnit]:
    """Keep a user request and all its agent/tool activity in one model input.

    Capture supplies turn ordinals; native conversations also delimit turns with
    user messages. Tool results with a user role are still part of the agent turn.
    Windowed callers retain their raw source labels and offsets, without slicing.
    """
    groups = []
    current = []
    ordinal = None
    started = False
    seqs = set()
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        seq = event.get("seq")
        if type(seq) is int:
            if seq in seqs:
                raise ValueError("conversation source seq values must be unique")
            seqs.add(seq)
        turn = event.get("turn")
        kind = _unit_kind(event)
        user = kind == "user"
        new_ordinal = turn is not None and ordinal is not None and turn != ordinal
        new_user = user and started and (turn is None or ordinal is None)
        if current and (new_user or new_ordinal):
            groups.append(current)
            current = []
            ordinal = None
            started = False
        current.append((index, event))
        started = started or kind != "session"
        if turn is not None:
            ordinal = turn
    if current:
        groups.append(current)

    units = []
    for group in groups:
        if windowed:
            units.append(ConversationWindow(
                kind="turn", events=[event for _, event in group], window_index=len(units),
                extraction_formation="turn",
                source_spans=[{"index": index, "seq": event.get("seq"), "start": 0,
                               "end": len(str(event.get("text") or "")),
                               **({"tool_call_id": event["tool_call_id"]} if event.get("tool_call_id") else {})}
                              for index, event in group],
                related=[_relationship(event) for _, event in group if _tool(event)]))
        else:
            kept = [event for unit in segment_events([event for _, event in group]) for event in unit.events]
            if kept:
                units.append(ClaimUnit(kind="turn", events=kept, extraction_formation="turn"))
    return units


def bounded_agent_turns(events: list[dict], *, windowed: bool = False,
                        input_tokens: int | None = None, render=None,
                        prompt_version: str = DEFAULT_PROMPT_VERSION) -> list[ClaimUnit]:
    """One complete turn when it fits; lossless source windows only for oversized turns.

    Never combine turns to fill the context. Input budgets already reserve output.
    `None` retains the library caller's explicitly unbudgeted behavior.
    """
    from .conversation import conversation_windows, subdivide_window
    from .turn_render import render_turn_messages
    render = render or render_turn_messages
    units = agent_turns(events, windowed=windowed)
    if input_tokens is None:
        return units
    if input_tokens <= 0:
        raise ValueError("turn input budget must be positive")
    position = {id(event): index for index, event in enumerate(events)}
    result = []

    def fits(unit):
        return prompt_token_bound(render(unit, (), prompt_version), unit.seqs) <= input_tokens

    def accept(unit):
        if fits(unit):
            result.append(unit)
            return
        children = subdivide_window(unit)
        if children is None:
            raise ValueError("turn input budget cannot accommodate a source window and its prompt")
        for child in children:
            accept(child)

    for unit in units:
        if fits(unit):
            result.append(unit)
            continue
        messages = render(unit, (), prompt_version)
        source_size = len(unit.joined_text().encode("utf-8"))
        overhead = max(0, prompt_token_bound(messages, unit.seqs) - source_size)
        # At most four UTF-8 bytes per character. Re-measure each rendered
        # window too: labels and related tool structure also consume context.
        chars = max(256, (input_tokens - overhead) // 4)
        for part in conversation_windows(unit.events, max_chars=chars):
            for span in part.source_spans:
                span["index"] = position[id(unit.events[span["index"]])]
            accept(part)
    return result


def output_recovery_windows(unit, *, positions, input_tokens=None, render=None,
                            prompt_version=DEFAULT_PROMPT_VERSION):
    """After exhausted output repairs, recover only this turn in lossless windows.

    A fitting turn is always tried whole first. Recovery changes its formation
    once; ordinary windows retain the existing finite subdivision budget.
    """
    from .conversation import conversation_windows, subdivide_window
    from .turn_render import render_turn_messages
    if getattr(unit, "extraction_formation", None) != "turn":
        return subdivide_window(unit) if getattr(unit, "lossless", False) else None
    render = render or render_turn_messages
    windows = conversation_windows(unit.events)
    for window in windows:
        for span in window.source_spans:
            span["index"] = positions[id(unit.events[span["index"]])]
    if len(windows) == 1:
        windows = subdivide_window(windows[0])
    if not windows:
        return None
    bounded = []

    def accept(window):
        if input_tokens is None or prompt_token_bound(
                render(window, (), prompt_version), window.seqs) <= input_tokens:
            bounded.append(window)
            return True
        children = subdivide_window(window)
        return children is not None and all(accept(child) for child in children)

    return bounded if all(accept(window) for window in windows) else None
