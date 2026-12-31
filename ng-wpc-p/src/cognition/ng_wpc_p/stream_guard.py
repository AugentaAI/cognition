"""Stop and resample streamed responses with runaway strings or padding.

The guard measures JSON as it arrives and returns a chat response with
stream statistics. It can terminate a stream before reaching the token cap."""
from __future__ import annotations

from typing import Iterator, Optional

from cognition.llm_transport import RETRYABLE_STATUS, TransportError

#: The `finish_reason` of an answer this module stopped. Not a provider value, so nothing else
#: produces it.
RUNAWAY = "runaway"


#: Characters of a bare run: what a list of numbers is made of, outside any string.
_BARE = frozenset("0123456789,.-+eE \t\r\n")


class LongStringScanner:
    """The two shapes of a claims answer that does not end, measured as it is written.

    `longest` is the longest JSON string (an escape sequence counts once): a claim that never
    stops, or a copied tool output. `longest_gap` is the longest run of whitespace outside strings,
    which a strict JSON grammar allows without bound: one answer padded 24K characters of tabs and
    spaces, where a normal one never has more than 7. `longest_bare` (digits, commas, signs and
    whitespace outside strings) measures a seq array the model keeps extending, `9999,9999,...`;
    it is measured, not guarded, because the strict schema bounds those arrays instead
    (`LlmSynthesizer.seq_enum`). `feed` reports the first time the string or the gap passes its
    limit (a limit of 0 is not checked). Keys and the JSON structure are skipped, so a fragment
    boundary anywhere (mid-escape included) is handled."""

    def __init__(self, limit: int, gap_limit: int = 0):
        self.limit = limit
        self.gap_limit = gap_limit
        self.longest = 0
        self.longest_gap = 0
        self.longest_bare = 0
        self._inside = False
        self._escaped = False
        self._run = 0
        self._gap = 0
        self._bare = 0

    def feed(self, text: str) -> bool:
        for ch in text:
            if not self._inside:
                if ch == '"':
                    self._inside, self._run, self._gap, self._bare = True, 0, 0, 0
                    continue
                if ch in _BARE:
                    self._bare += 1
                    self.longest_bare = max(self.longest_bare, self._bare)
                else:
                    self._bare = 0
                if ch.isspace():
                    self._gap += 1
                    if self._gap > self.longest_gap:
                        self.longest_gap = self._gap
                        if self.gap_limit and self._gap > self.gap_limit:
                            return True
                else:
                    self._gap = 0
                continue
            if self._escaped:
                self._escaped = False
            elif ch == "\\":
                self._escaped = True
                continue
            elif ch == '"':
                self._inside = False
                continue
            self._run += 1
            if self._run > self.longest:
                self.longest = self._run
                if self.limit and self._run > self.limit:
                    return True
        return False


def read_guarded_stream(chunks: Iterator[Optional[dict]], limit: int, gap_limit: int = 0) -> dict:
    """Assemble `chunks` (from `llm_transport.stream_json`) into a chat/completions response,
    stopping as soon as one JSON string in the content passes `limit` characters, or a run of
    whitespace outside strings passes `gap_limit`.

    The result has the non-streamed shape: `choices[0].message.content`, `finish_reason`, and the
    `provider`, `model`, `id` and `usage` the stream reported (usage arrives on its last chunk, so
    a stopped stream has none; `stream_stats.content_chars` says how much was written). An
    in-band `{"error": ...}` raises a `TransportError` with the error's status, `retryable` only
    before any content arrived, so `retrying` never re-sends a partly written answer. The status
    still goes to `primary_first`, which re-sends by status alone: a partial claims answer reaches
    no one and cannot be parsed, so asking the next provider loses nothing. The stream is always
    closed."""
    scanner = LongStringScanner(limit, gap_limit) if limit and limit > 0 else None
    parts: list = []
    meta: dict = {}
    finish = None
    usage = None
    stopped = False
    try:
        for chunk in chunks:
            if chunk is None:
                continue                      # a heartbeat (`: OPENROUTER PROCESSING`)
            if not isinstance(chunk, dict):
                raise TransportError("malformed chat/completions stream chunk")
            if "error" in chunk:
                detail = chunk.get("error")
                code = detail.get("code") if isinstance(detail, dict) else None
                status = code if type(code) is int else None
                raise TransportError("chat/completions stream failed", status=status,
                                     retryable=not parts and status in RETRYABLE_STATUS)
            for key in ("id", "model", "provider"):
                if chunk.get(key) is not None:
                    meta[key] = chunk[key]
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                continue
            choice = choices[0]
            # `delta` on a stream; `message` from a server that ignored `stream: true`.
            part = choice.get("delta") if isinstance(choice.get("delta"), dict) else choice.get("message")
            text = part.get("content") if isinstance(part, dict) else None
            if isinstance(text, str) and text:
                parts.append(text)
                if scanner is not None and scanner.feed(text):
                    stopped = True
                    finish = RUNAWAY
                    break
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    finally:
        close = getattr(chunks, "close", None)
        if callable(close):
            close()
    content = "".join(parts)
    response = {**meta, "choices": [{"index": 0, "finish_reason": finish,
                                     "message": {"role": "assistant", "content": content}}],
                "stream_stats": {"content_chars": len(content), "stopped": stopped,
                                   "longest_string": scanner.longest if scanner else None,
                                   "longest_gap": scanner.longest_gap if scanner else None}}
    if usage is not None:
        response["usage"] = usage
    return response
