"""Which of a trajectory's steps reach claim extraction, and how tool metadata is removed.

Two kinds of source are dropped before any unit or window forms, so no model call ever sees them:

* **Tool activity.** Calls, results and denials: every `role: "tool"` step, every `kind: "error"`
  step, and every `kind: "tool"` step. A user or assistant `kind: "tool"` step that also spells
  prose keeps only its prose, as a plain `msg`, once its tool segments are gone:
  - the capture markers `[tool_use:Name] <input>` and `[tool_result] <output>`;
  - Anthropic `tool_use` / `tool_result` / `*_tool_use` / `*_tool_result` content blocks;
  - placeholders such as `[server_tool_use]`.
  A tool step with no recognizable tool segment is dropped whole, because none of its text can be
  told apart as prose. The same segments are removed from a user or assistant `msg`.
* **Opaque signed or encrypted content.** These are harness artifacts, not trajectory text:
  - `encrypted_content` (any ASCII spelling: `encryptedContent`, `encrypted-content`, …), and a
    `signature` whose value is an opaque token (at least 32 characters, all base64, base64url or
    hex), never a readable one such as a function signature;
  - `redacted_thinking` blocks and the `[redacted_thinking]` / `[encrypted_content]` placeholders;
  - armored blocks labelled `PGP SIGNATURE`, `PGP MESSAGE`, `SSH SIGNATURE`, `AGE ENCRYPTED FILE`,
    `ENCRYPTED PRIVATE KEY`, `PKCS7` or `CMS`. Other labels, such as `COMMIT MESSAGE`, stay.

`[thinking] …` reasoning text and user and agent prose stay. A step emptied by the filter is
dropped. A step's `role`, `kind` and `text` count only when they are strings. The landed experience,
and its `data` channel are untouched: this decides only what extraction reads. A step
the filter does not change is returned as the same object, so its text and offsets are
byte-identical.

The text filter follows two rules:
- every pattern scans tenant text in linear time, and nothing recurses on its nesting;
- a step's text takes the JSON path only when it is *portable* JSON (`_json_end`): at most
  `MAX_JSON_DEPTH` deep, integers of at most 15 digits, other numbers non-integer and within
  [1e-4, 1e16), no NaN or Infinity, no surrogate escape, and no key that is integer-like, escaped or
  `__proto__`. On such JSON, `json.dumps` and `JSON.stringify` agree byte for byte. Anything else
  takes the text path.
"""
from __future__ import annotations

import json
import re
from typing import Any, List, Optional, Tuple

#: Folded into every trajectory cache granularity (`core.process_experience`): a change to what
#: this module drops changes what the model saw, so an artifact cached under another rule is stale.
SOURCE_FILTER_VERSION = "sf1"
MAX_JSON_DEPTH = 64

_SPEAKERS = frozenset({"user", "assistant"})
#: A kept step stops describing a tool once its tool segments are gone.
_TOOL_FIELDS = ("tool_name", "tool_status", "tool_call_id", "tool_calls", "tool_results")

_CALL = re.compile(r"^\[tool_use:([^\]\n]+)\][ \t]*", re.MULTILINE)
_RESULT = re.compile(r"^\[tool_result\]\s?", re.MULTILINE)
#: A capture placeholder for a tool block with no text (`[server_tool_use]`, `[mcp_tool_result]`).
#: It needs a prefix, so it never matches the `[tool_use:Name]` / `[tool_result]` markers.
_TOOL_PLACEHOLDER = re.compile(r"\[[a-z_]+_tool_(?:use|result)\]")
_OPAQUE_PLACEHOLDER = re.compile(r"\[(?:redacted_thinking|encrypted_content)\]")
#: A possibly opaque key's string value embedded in prose or a tool's JSON output. It starts only at
#: a quote; whether it is opaque (`_opaque`) and the adjacent comma it takes with it are decided by
#: `_strip_opaque_pairs`. The key matches ASCII case variants only, as JavaScript's `i` flag does.
_OPAQUE_PAIR = re.compile(r'"((?ai:signature|encrypted[_-]?content))"\s*:\s*"((?:[^"\\]|\\.)*)"')
_TRAILING_COMMA = re.compile(r"\s*,\s*")
#: A reasoning signature: one opaque base64, base64url or hex token, never readable text.
_OPAQUE_TOKEN = re.compile(r"[A-Za-z0-9+/=_-]{32,}")
#: An armor line. The label cannot contain a dash and is bounded, so each marker is one short scan.
_ARMOR_MARKER = re.compile(r"-----(BEGIN|END) ([A-Z0-9 ]{1,64})-----")
_ARMOR_LABELS = frozenset({"PGP SIGNATURE", "PGP MESSAGE", "SSH SIGNATURE", "AGE ENCRYPTED FILE",
                           "ENCRYPTED PRIVATE KEY", "PKCS7", "CMS"})
_JSON_SPACE = " \t\n\r"
_NUMBER = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?")
_STRING_RUN = re.compile(r'[^"\\\x00-\x1f\ud800-\udfff]*')
_INDEX_KEY = re.compile(r"0|[1-9][0-9]*")

_NOT_JSON = object()


def extraction_sources(events: List[Any]) -> List[Tuple[int, dict]]:
    """`(position in events, step)` for each step claim extraction reads, in source order.

    The position is the step's index in `events` as given, so a window's source span can still
    name the caller's own message after earlier steps were dropped. Dicts only; the input is never
    mutated."""
    kept = []
    for index, event in enumerate(events or ()):
        if isinstance(event, dict):
            filtered = _filter_event(event)
            if filtered is not None:
                kept.append((index, filtered))
    return kept


def extraction_events(events: List[Any]) -> List[dict]:
    """The steps claim extraction reads, in source order (`extraction_sources` without positions)."""
    return [event for _, event in extraction_sources(events)]


def _string(value: Any) -> str:
    """A step field as the filter reads it: a string, or nothing."""
    return value if isinstance(value, str) else ""


def _filter_event(event: dict) -> Optional[dict]:
    role = _string(event.get("role")).lower()
    kind = _string(event.get("kind")).lower()
    if role == "tool" or kind == "error":
        return None
    tool_activity = kind == "tool"
    speaker = role in _SPEAKERS
    original = _string(event.get("text"))
    text, removed_tool = original, False
    value = _json(original)
    if value is not _NOT_JSON:
        if speaker and isinstance(value, list):
            blocks = [block for block in value if not _is_tool_block(block)]
            removed_tool = len(blocks) != len(value)
            value = blocks
        if isinstance(value, list):
            value, scrubbed = _scrub(value)
        else:
            # Scrubbed as a one-item list, so a whole-text redacted or emptied block goes too.
            wrapped, scrubbed = _scrub([value])
            value = wrapped[0] if wrapped else None
        if removed_tool or scrubbed:
            text = json.dumps(value, ensure_ascii=False, separators=(",", ":")) if value else ""
    else:
        if speaker:
            text, removed_tool = _strip_tool_markers(text)
            text, placeholders = _TOOL_PLACEHOLDER.subn("", text)
            removed_tool = removed_tool or bool(placeholders)
        text = _strip_opaque(text)
    if tool_activity and not (speaker and removed_tool):
        return None
    if not text.strip():
        return None
    if not (tool_activity or removed_tool):
        return event if text == original else {**event, "text": text}
    out = {key: val for key, val in event.items() if key not in _TOOL_FIELDS}
    out.update(kind="msg", text=text)
    return out


def _json(text: str) -> Any:
    """The text's value when it is one portable JSON array or object, else `_NOT_JSON`."""
    stripped = text.strip()
    if not stripped.startswith(("[", "{")):
        return _NOT_JSON
    end, portable = _json_end(stripped, 0)
    if end != len(stripped) or not portable:
        return _NOT_JSON
    try:
        return json.loads(stripped)
    except ValueError:
        return _NOT_JSON


def _json_end(s: str, start: int) -> Tuple[int, bool]:
    """`(end, portable)` for the JSON value starting exactly at `start` (Python's `raw_decode`
    boundary), or `(-1, False)` when no value nested at most `MAX_JSON_DEPTH` deep starts there.

    Iterative, with an explicit stack: nothing here recurses on the text's nesting. `portable` is
    False when `json.dumps` and `JSON.stringify` could disagree on the value: an integer over 15
    digits; a fractional or exponent number that is integer-valued or outside [1e-4, 1e16); NaN or
    Infinity; a surrogate escape or raw surrogate; or an object key that is integer-like (JavaScript
    orders those first), escaped, or `__proto__`."""
    n, i, portable = len(s), start, True
    closers: List[str] = []
    mode = "value"

    def space(j: int) -> int:
        while j < n and s[j] in _JSON_SPACE:
            j += 1
        return j

    def string(j: int) -> Tuple[int, bool]:
        clean, j = True, j + 1
        while True:
            j = _STRING_RUN.match(s, j).end()
            if j >= n:
                return -1, False
            ch = s[j]
            if ch == '"':
                return j + 1, clean
            if ch == "\\":
                escape = s[j + 1:j + 2]
                if escape == "u":
                    digits = s[j + 2:j + 6]
                    if len(digits) != 4 or any(c not in "0123456789abcdefABCDEF" for c in digits):
                        return -1, False
                    if 0xD800 <= int(digits, 16) <= 0xDFFF:
                        clean = False
                    j += 6
                elif escape and escape in '"\\/bfnrt':
                    j += 2
                else:
                    return -1, False
            elif ch < " ":
                return -1, False
            else:                          # a raw surrogate
                clean = False
                j += 1

    while True:
        if mode == "value":
            if i >= n:
                return -1, False
            ch = s[i]
            if ch in "[{":
                if len(closers) >= MAX_JSON_DEPTH:
                    return -1, False
                closers.append("]" if ch == "[" else "}")
                i = space(i + 1)
                if i < n and s[i] == closers[-1]:
                    closers.pop()
                    i, mode = i + 1, "after"
                else:
                    mode = "key" if ch == "{" else "value"
                continue
            if ch == '"':
                i, clean = string(i)
                if i < 0:
                    return -1, False
                portable = portable and clean
            elif s.startswith(("true", "null"), i):
                i += 4
            elif s.startswith("false", i):
                i += 5
            elif s.startswith("NaN", i):
                i, portable = i + 3, False
            elif s.startswith("Infinity", i):
                i, portable = i + 8, False
            elif s.startswith("-Infinity", i):
                i, portable = i + 9, False
            else:
                number = _NUMBER.match(s, i)
                if number is None:
                    return -1, False
                if number[2] or number[3]:
                    # Both runtimes print a non-integer double in [1e-4, 1e16) as the same shortest
                    # positional digits; outside it, or integer-valued (`1.0` vs `1`), they differ.
                    value = float(number[0])
                    if value.is_integer() or not 1e-4 <= abs(value) < 1e16:
                        portable = False
                elif len(number[1]) > 15:
                    portable = False
                i = number.end()
            mode = "after"
        elif mode == "key":
            if i >= n or s[i] != '"':
                return -1, False
            end, clean = string(i)
            if end < 0:
                return -1, False
            key = s[i + 1:end - 1]
            if not clean or "\\" in key or key == "__proto__" or _INDEX_KEY.fullmatch(key):
                portable = False
            i = space(end)
            if i >= n or s[i] != ":":
                return -1, False
            i, mode = space(i + 1), "value"
        else:                              # after a value
            if not closers:
                return i, portable
            i = space(i)
            if i >= n:
                return -1, False
            if s[i] == ",":
                i = space(i + 1)
                mode = "key" if closers[-1] == "}" else "value"
            elif s[i] == closers[-1]:
                closers.pop()
                i += 1
            else:
                return -1, False


def _is_tool_block(block: Any) -> bool:
    kind = block.get("type") if isinstance(block, dict) else None
    return isinstance(kind, str) and (kind in ("tool_use", "tool_result")
                                      or kind.endswith(("_tool_use", "_tool_result")))


def _strip_tool_markers(text: str) -> Tuple[str, bool]:
    """Remove each `[tool_use:…]` input and `[tool_result]` output, keeping the prose around them.

    A call's input ends where `turn_render` ends it: after its JSON value when more text follows on
    a new line, otherwise at the next marker (a custom tool's raw input, such as Codex's
    apply_patch, is all input). A result's output runs to the next marker."""
    marks = sorted([(m.start(), m.end(), True) for m in _CALL.finditer(text)]
                   + [(m.start(), m.end(), False) for m in _RESULT.finditer(text)])
    if not marks:
        return text, False
    kept = [text[:marks[0][0]]]
    for index, (_, end, is_call) in enumerate(marks):
        stop = marks[index + 1][0] if index + 1 < len(marks) else len(text)
        if not is_call:
            continue
        body = text[end:stop]
        consumed, _ = _json_end(body, len(body) - len(body.lstrip()))
        if consumed < 0:
            continue
        remainder = body[consumed:]
        if remainder.lstrip(" \t").startswith("\n"):
            kept.append(remainder)
    return "".join(kept), True


def _strip_opaque(text: str) -> str:
    text = _strip_armored(text)
    text = _OPAQUE_PLACEHOLDER.sub("", text)
    return _strip_opaque_pairs(text)


def _strip_armored(text: str) -> str:
    """Remove each armored block with a signed or encrypted label (`_ARMOR_LABELS`): a BEGIN line
    through the nearest later END line with the same label. Markers are found left to right
    without overlap. A BEGIN with no matching END stays, so a clearsigned `PGP SIGNED MESSAGE`
    keeps its readable text and loses only its signature block. One pass over the markers, with
    one forward pointer per label, keeps this linear however many unmatched BEGIN lines repeat."""
    markers = list(_ARMOR_MARKER.finditer(text))
    if not markers:
        return text
    ends: dict = {}
    for marker in markers:
        if marker[1] == "END":
            ends.setdefault(marker[2], []).append(marker)
    seen = {label: 0 for label in ends}
    kept, cursor = [], 0
    for marker in markers:
        label = marker[2]
        if marker[1] != "BEGIN" or marker.start() < cursor or label not in _ARMOR_LABELS:
            continue
        found = ends.get(label, ())
        index = seen.get(label, 0)
        while index < len(found) and found[index].start() < marker.end():
            index += 1
        if label in seen:
            seen[label] = index
        if index == len(found):
            continue
        kept.append(text[cursor:marker.start()])
        cursor = found[index].end()
        seen[label] = index + 1
    kept.append(text[cursor:])
    return "".join(kept)


def _strip_opaque_pairs(text: str) -> str:
    """Remove each opaque key's string value with one adjacent comma: the comma after it (and the
    whitespace around that comma) when there is one, else a comma before it across whitespace."""
    kept, cursor = [], 0
    for pair in _OPAQUE_PAIR.finditer(text):
        if not _opaque(pair[1], pair[2]):
            continue
        start, end = pair.start(), pair.end()
        trailing = _TRAILING_COMMA.match(text, end)
        if trailing:
            end = trailing.end()
        else:
            back = start
            while back > cursor and text[back - 1].isspace():
                back -= 1
            if back > cursor and text[back - 1] == ",":
                start = back - 1
        kept.append(text[cursor:start])
        cursor = end
    kept.append(text[cursor:])
    return "".join(kept)


def _opaque(key: str, value: Any) -> bool:
    """`encrypted_content` under any ASCII spelling, or a `signature` whose value is a token."""
    normalized = re.sub(r"[^A-Za-z0-9]", "", key).lower()
    if normalized == "encryptedcontent":
        return True
    return (normalized == "signature" and isinstance(value, str)
            and _OPAQUE_TOKEN.fullmatch(value) is not None)


def _has_content(block: dict) -> bool:
    return any((isinstance(val, str) and val.strip()) or (isinstance(val, (list, dict)) and val)
               or (val is not None and not isinstance(val, (str, list, dict)))
               for key, val in block.items() if key not in ("type", "id"))


def _scrub(value: Any) -> Tuple[Any, bool]:
    """`(value, changed)` with opaque keys, `redacted_thinking` blocks and opaque text removed.

    A typed block left with nothing but its type and id once its opaque parts are gone (a thinking
    block that was only a signature, a reasoning item that was only `encrypted_content`) is
    removed too."""
    if isinstance(value, str):
        cleaned = _strip_opaque(value)
        return cleaned, cleaned != value
    if isinstance(value, list):
        out, changed = [], False
        for item in value:
            if isinstance(item, dict) and item.get("type") == "redacted_thinking":
                changed = True
                continue
            cleaned, item_changed = _scrub(item)
            if item_changed and isinstance(cleaned, dict) and "type" in cleaned and not _has_content(cleaned):
                changed = True
                continue
            out.append(cleaned)
            changed = changed or item_changed
        return out, changed
    if isinstance(value, dict):
        out, changed = {}, False
        for key, item in value.items():
            if _opaque(key, item):
                changed = True
                continue
            if isinstance(item, dict) and item.get("type") == "redacted_thinking":
                changed = True
                continue
            cleaned, item_changed = _scrub(item)
            out[key] = cleaned
            changed = changed or item_changed
        return out, changed
    return value, False
