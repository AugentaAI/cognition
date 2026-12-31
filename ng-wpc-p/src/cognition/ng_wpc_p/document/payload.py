"""Read text, blocks, records, base64 data or an object reference as a document.

Unknown shapes are reported to the decoder. Invalid base64 raises an error.
Document keys identify the source independently of its current contents."""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, List, Optional

# Supported text fields in precedence order.
_TEXT_KEYS = ("text", "body", "content")

# A stable identifier lets a new version replace an existing document.
# Exclude filename because two directories may hold the same basename.
_KEY_FIELDS = ("documentId", "path", "id")

_UNSAFE_KEY = re.compile(r"[^A-Za-z0-9._-]+")

#: Cap on the readable half of a key. Long enough for a real repo path, short enough that a
#: node id stays greppable.
KEY_MAX_CHARS = 80

#: Chars of the content hash used as a key, and as the disambiguating suffix on a sanitized one.
KEY_HASH_CHARS = 16
SUFFIX_HASH_CHARS = 8


@dataclass(frozen=True)
class DocumentPayload:
    """One landed document, read out of ``data`` but not yet decoded.

    Exactly one of ``text`` / ``blob`` is set for a readable payload; both are ``None`` when the
    shape was not recognized (``shape == "unknown"``).
    """

    text: Optional[str] = None
    blob: Optional[bytes] = None
    media_type: Optional[str] = None
    filename: Optional[str] = None
    path: Optional[str] = None
    #: The raw, UNSANITIZED producer key (`data.documentId`, `data.path` or `data.id`), when one
    #: was supplied.
    producer_key: Optional[str] = None
    #: What the document is CALLED where a model or a grounding check reads it: `path`, else the
    #: `sourcePath` (use a relative path or the basename of an absolute path,
    #: so an absolute path cannot put a home directory into a prompt), else `filename`,
    #: else an inline document's `title`. Display names never change the producer key.
    #: Display only -- it never picks a decoder, because an extension the decoders do not know
    #: would turn a readable memory file into `unsupported_format`.
    display_name: Optional[str] = None
    #: Producer timestamp, if supplied.
    ts: Optional[str] = None
    shape: str = "unknown"


def _as_text(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None


def _string_ts(value: Any) -> Optional[str]:
    ts = value.get("ts") if isinstance(value, dict) else None
    return ts if isinstance(ts, str) and ts.strip() else None


def _producer_key(data: Any) -> Optional[str]:
    if not isinstance(data, dict):
        return None
    for field in _KEY_FIELDS:
        raw = data.get(field)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        # An integer id is a perfectly good stable key; `str()` it rather than ignore it.
        if isinstance(raw, int) and not isinstance(raw, bool):
            return str(raw)
    return None


def _basename(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    tail = path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return tail or None


def _display_name(data: Any, path: Optional[str], filename: Optional[str]) -> Optional[str]:
    if path:
        return path
    source = _as_text(data.get("sourcePath")) if isinstance(data, dict) else None
    if source and source.strip():
        source = source.strip()
        absolute = source.startswith(("/", "\\", "~")) or (len(source) > 1 and source[1] == ":")
        return _basename(source) if absolute else source
    if filename:
        return filename
    title = _as_text(data.get("title")) if isinstance(data, dict) else None
    return title.strip() if title and title.strip() else None


def read_document_payload(data: Any, *, blob: Optional[bytes] = None) -> DocumentPayload:
    """Read ``data`` into a `DocumentPayload`. Never raises except on undecodable base64.

    ``blob`` is a reference's bytes, already fetched and verified (`source.read_reference`).
    Everything else -- media type, filename, producer key -- is still read from ``data``, so a
    referenced document and the same file shipped inline decode identically."""
    path = _as_text(data.get("path")) if isinstance(data, dict) else None
    filename = (_as_text(data.get("filename")) if isinstance(data, dict) else None) or _basename(path)
    media_type = None
    if isinstance(data, dict):
        media_type = _as_text(data.get("mediaType")) or _as_text(data.get("media_type"))
        # The agent-memory record names its MIME type `format` ("text/markdown"). Only a value
        # shaped like a media type counts: `format` is a common enough word that a producer may
        # mean something else by it, and a guessed decoder is worse than none.
        declared = _as_text(data.get("format"))
        if not media_type and declared and "/" in declared:
            media_type = declared
    common = {
        "media_type": media_type,
        "filename": filename,
        "path": path,
        "producer_key": _producer_key(data),
        "display_name": _display_name(data, path, filename),
        "ts": _string_ts(data),
    }

    if blob is not None:
        return DocumentPayload(blob=blob, shape="reference", **common)

    if isinstance(data, str):
        return DocumentPayload(text=data, shape="string", **{**common, "ts": None})

    if isinstance(data, dict):
        encoding = _as_text(data.get("encoding"))
        content = data.get("content")
        if encoding and encoding.strip().lower() == "base64" and isinstance(content, str):
            try:
                blob = base64.b64decode(content, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"data.content is not valid base64: {exc}") from exc
            return DocumentPayload(blob=blob, shape="base64", **common)
        for key in _TEXT_KEYS:
            text = _as_text(data.get(key))
            if text is not None:
                return DocumentPayload(text=text, shape="text-field", **common)
        return DocumentPayload(shape="unknown", **common)

    if isinstance(data, list) and data:
        if all(isinstance(item, str) for item in data):
            return DocumentPayload(text="\n\n".join(data), shape="string-list", **common)
        if all(isinstance(item, dict) for item in data):
            blocks: List[str] = []
            for item in data:
                for key in _TEXT_KEYS:
                    text = _as_text(item.get(key))
                    if text is not None:
                        blocks.append(text)
                        break
            if blocks:
                first_ts = next((ts for ts in (_string_ts(i) for i in data) if ts), None)
                return DocumentPayload(text="\n\n".join(blocks), shape="object-list",
                                       **{**common, "ts": first_ts})

    return DocumentPayload(shape="unknown", **common)


def canonical_data_bytes(data: Any) -> bytes:
    """Serialize document data deterministically for hashing within Python."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      default=str).encode("utf-8")


def sanitize_key(raw: str) -> str:
    """A producer key reduced to what may appear in a node id, without losing distinctness.

    `a/b.md` and `a_b.md` both sanitize to `a_b.md`, which would merge two documents into one
    id space -- so whenever sanitizing CHANGED the string (or truncated it), a hash of the
    original is appended. The readable half stays readable; the distinctness comes from the
    suffix. An input with nothing usable returns `""` and the caller falls back to a content
    hash.
    """
    cleaned = _UNSAFE_KEY.sub("_", raw).strip("._-")
    truncated = cleaned[:KEY_MAX_CHARS].strip("._-")
    if not truncated:
        return ""
    if truncated != raw:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:SUFFIX_HASH_CHARS]
        return f"{truncated}-{digest}"
    return truncated


def document_key(data: Any) -> str:
    """Use a sanitized producer key or, when absent, a content hash.

    Providing a stable path lets a new version replace the previous document.
    With only a hash, editing the content creates a separate document."""
    raw = _producer_key(data)
    if raw:
        sanitized = sanitize_key(raw)
        if sanitized:
            return sanitized
    return hashlib.sha256(canonical_data_bytes(data)).hexdigest()[:KEY_HASH_CHARS]
