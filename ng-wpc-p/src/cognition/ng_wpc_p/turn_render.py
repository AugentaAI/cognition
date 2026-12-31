"""Render a turn's lines in full: no head/tail bounds, no turn cap.

What bounds one model call is `packing`, which hands this renderer whole spans of a turn up to a
budget. Nothing here omits source text, so a claim is always formed from, and attested against,
everything it could draw on."""
from dataclasses import dataclass
import json
import re
from typing import Sequence

from . import prompts
from .segment import ClaimUnit, segment_events

#: t3: every line in full. t2 bounded results to 1,200 + 400 characters, prose to
#: 6,000 + 1,000, a call's input to one 300-character field, and the turn to 60,000.
TURN_RENDER_VERSION = "t3"

STRUCTURAL_VOCABULARY = frozenset({
    "seq", "seqs", "user", "agent", "tool", "ok", "error", "denied", "unrecorded",
    "outcome", "thinking", "recorded", "result", "output", "chars", "omitted",
})
_CALL = re.compile(r"^\[tool_use:([^\]]+)\][ \t]*", re.MULTILINE)
_RESULT = re.compile(r"^\[tool_result\]\s?", re.MULTILINE)
def _input(raw: str) -> str:
    """A call's whole input. JSON is re-serialized compactly; anything else is kept as sent."""
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return raw
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@dataclass
class _Line:
    seq: int
    label: str
    text: str
    category: str
    call: str = ""
    position: int = 0

    def render(self) -> str:
        return self.label + self.call + self.text


def _status(event: dict) -> str:
    status = event.get("tool_status")
    return status if status in ("ok", "error", "denied") else "unrecorded"


def _lines(unit: ClaimUnit) -> list[_Line]:
    lines: list[_Line] = []
    pending: list[tuple[int, str, str, int]] = []

    def tool(call, result_seq, output, status):
        seq, name, raw, position = call
        label = f"seq {seq}" if result_seq == seq else f"seqs {seq}-{result_seq}"
        lines.append(_Line(seq, f"[{label} | tool {name} {status}] ",
                           output,
                           "result", _input(raw) + " → ", position=position))

    # Unit boundaries stop a call from accidentally pairing across a user or prose unit.
    for part in segment_events(unit.events):
        pending.clear()
        for event in part.events:
            seq = int(event.get("seq", 0))
            text = str(event.get("text") or "").strip()
            calls = list(_CALL.finditer(text)) if event.get("role") == "assistant" else []
            if calls:
                prose = text[:calls[0].start()].strip()
                if prose:
                    lines.append(_Line(seq, f"[seq {seq} | agent] ",
                                       prose, "prose"))
                for index, match in enumerate(calls):
                    end = calls[index + 1].start() if index + 1 < len(calls) else len(text)
                    raw = text[match.end():end].strip()
                    trailing_prose = ""
                    # Claude serializes JSON inputs, then may append more text blocks.
                    # Codex custom tools carry raw multiline input (e.g. apply_patch);
                    # when it is not JSON, keep the whole block rather than guessing a boundary.
                    try:
                        _, consumed = json.JSONDecoder().raw_decode(raw)
                    except ValueError:
                        pass
                    else:
                        remainder = raw[consumed:]
                        # A partial JSON token in raw code (e.g. "1 + 2") is not
                        # a block boundary. Normalized text blocks start on a new line.
                        if not remainder.strip() or remainder.lstrip(" \t").startswith("\n"):
                            trailing_prose = remainder.strip()
                            raw = raw[:consumed]
                    position = 2 * index + 1
                    pending.append((seq, match[1], raw, position))
                    if trailing_prose:
                        lines.append(_Line(seq, f"[seq {seq} | agent] ",
                                           trailing_prose, "prose", position=position + 1))
            elif part.kind == "tool" and event.get("role") != "assistant":
                outputs = _RESULT.split(text)
                if _RESULT.match(text):
                    outputs = outputs[1:]
                for output in outputs:
                    if pending:
                        tool(pending.pop(0), seq, ("(no output)" if output.strip() in ("", '""') else output.strip()), _status(event))
                    elif output.strip():
                        name = str(event.get("tool_name") or "tool")
                        lines.append(_Line(seq, f"[seq {seq} | tool {name} {_status(event)}] ",
                                           output.strip(), "result"))
            elif text:
                role = "outcome " + _status(event) if part.kind == "outcome" else (
                    "user" if event.get("role") == "user" else "agent")
                lines.append(_Line(seq, f"[seq {seq} | {role}] ",
                                   text, "prose"))
        for call in pending:
            tool(call, call[0], "no recorded result", "unrecorded")
    return sorted(lines, key=lambda line: (line.seq, line.position))


def render_turn_text(unit: ClaimUnit) -> str:
    if getattr(unit, "lossless", False):
        from .conversation import render_window_text
        return render_window_text(unit)
    return "\n".join(line.render() for line in _lines(unit))


def render_turn_messages(unit: ClaimUnit, context: Sequence[str], prompt_version: str) -> list[dict]:
    content = render_turn_text(unit)
    version = prompts.unit_prompt_version(prompt_version, unit)
    if (trailer := prompts.trailer(version)) is not None:
        content += "\n\n" + trailer
    return [{"role": "system", "content": prompts.get_prompt(version)},
            {"role": "user", "content": content}]
