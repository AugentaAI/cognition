"""Estimate token counts from the decoded document and rendered chunk prompts.

The prompt is included in every call. Counts exclude retries and resampling.
The number of chunks follows the same segmentation as processing."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

from .. import prompts
from .decode import decode_document
from .payload import read_document_payload
from .render import render_document_messages
from .segment import DEFAULT_CHUNK_CHARS, segment_text
from .source import DocumentBlobs, document_reference, read_reference

#: Bumped whenever the formula below changes, so a recorded estimate names the rule behind it.
ESTIMATOR_VERSION = "e1"
CHARS_PER_TOKEN = 3.5
#: The chat envelope around two messages that no character count sees.
CHAT_FRAMING_TOKENS = 12
#: Claims out per token of chunk text in, and a floor for the JSON envelope an answer always has.
OUTPUT_RATIO = 0.35
OUTPUT_FLOOR_TOKENS = 40
#: Segmentation needs a timestamp to build its units; nothing estimated depends on it.
_NO_TIME = "1970-01-01T00:00:00Z"


@dataclass(frozen=True)
class DocumentEstimate:
    decode: str
    detail: Optional[str] = None
    format: Optional[str] = None
    pages: Optional[int] = None
    characters: int = 0
    paragraphs: int = 0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def as_dict(self) -> dict:
        body = {"estimator": ESTIMATOR_VERSION, "decode": self.decode, "format": self.format,
                "pages": self.pages, "characters": self.characters,
                "paragraphs": self.paragraphs, "calls": self.calls,
                "tokens": {"input": self.input_tokens, "output": self.output_tokens,
                           "total": self.input_tokens + self.output_tokens}}
        if self.detail:
            body["detail"] = self.detail
        return body


def _tokens(chars: int) -> int:
    return math.ceil(chars / CHARS_PER_TOKEN)


def estimate_document(data: Any, *, org: str, workspace: str,
                      document_blobs: Optional[DocumentBlobs],
                      chunk_chars: int = DEFAULT_CHUNK_CHARS, single_call_chars: int = 0,
                      whole_input_tokens: int = 0,
                      prompt_version: str = prompts.DEFAULT_DOCUMENT_PROMPT_VERSION,
                      max_tokens: int = 8192) -> DocumentEstimate:
    """The estimate for an uploaded document described by ``data`` -- the same `data` the upload
    publishes (`filename`, `mediaType`, `object: {sha256, size}`).

    ``org``/``workspace`` are the caller's AUTHENTICATED coordinates, the routing a landed
    experience would carry, so the key is derived exactly as `read_reference` derives it and a
    reference resolves only inside its own Workspace. A reference that is absent or whose bytes
    disagree is an `unreadable` estimate, as it would be an `unreadable` document;
    `DocumentSourceUnavailable` propagates, because a store that could not be asked says nothing
    about the document.
    """
    routing = {"routing": {"orgId": org, "workspaceId": workspace}}
    try:
        reference = document_reference(data)
        blob = None if reference is None else read_reference(routing, reference, document_blobs)
        payload = read_document_payload(data, blob=blob)
    except ValueError as exc:
        return DocumentEstimate(decode="unreadable", detail=str(exc))

    decoded = decode_document(payload)
    pages = len(decoded.pages) if decoded.pages is not None else None
    if not decoded.ok:
        return DocumentEstimate(decode=decoded.status, detail=decoded.detail,
                                format=decoded.format, pages=pages)

    paragraphs, units = segment_text(decoded.text, pages=decoded.pages, chunk_chars=chunk_chars,
                                     single_call_chars=single_call_chars,
                                     whole_input_tokens=whole_input_tokens, prompt_version=prompt_version,
                                     ts=_NO_TIME, modality=decoded.modality,
                                     document=payload.display_name or "document")
    # 0 is the synthesizer's "send no ceiling", not a ceiling of zero.
    ceiling = max_tokens if max_tokens > 0 else math.inf
    input_tokens = output_tokens = 0
    for unit in units:
        system, user = render_document_messages(unit, (), prompt_version)
        chunk_text = len(user["content"])
        input_tokens += _tokens(len(system["content"]) + chunk_text) + CHAT_FRAMING_TOKENS
        output_tokens += int(min(ceiling, math.ceil(OUTPUT_RATIO * _tokens(chunk_text))
                                 + OUTPUT_FLOOR_TOKENS))
    return DocumentEstimate(decode=decoded.status, format=decoded.format, pages=pages,
                            characters=sum(len(p.text) for p in paragraphs),
                            paragraphs=len(paragraphs), calls=len(units),
                            input_tokens=input_tokens, output_tokens=output_tokens)
