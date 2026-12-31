"""Identify documents, their revisions and the node IDs they own.

Parts of a split document have distinct node prefixes. Reprocessing one
part preserves current siblings. A tombstone retires the entire document.
Use capturedAt or the original receivedAt time to order revisions, since a
deletion can carry the same sourceUpdatedAt as the last live version."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, List, Optional

from .payload import canonical_data_bytes, document_key


def _string(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _count(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _instant(value: Any) -> Optional[str]:
    """Parse a timestamp with an explicit UTC offset, returning None on failure."""
    text = _string(value)
    if text is None:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.utcoffset() is None:
            return None
        parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None
    return text


def document_prefix(src: str, sid: str, key: str) -> str:
    """`{src}:{sid}:doc:{key}:` -- the id namespace ONE document owns.

    The trailing colon is load-bearing: supersession is a PREFIX scan, so without it a document
    keyed `notes` would own the stored nodes of one keyed `notes2`. The literal `doc` segment
    cannot collide with a trajectory prefix, whose third segment is always `{min}-{max}` digits.
    """
    return f"{src}:{sid}:doc:{key}:"


@dataclass(frozen=True)
class DocumentIdentity:
    src: str
    sid: str
    key: str
    #: `data.documentId`, raw. Its presence is what switches on the part-scoped id scheme.
    document_id: Optional[str]
    part: int
    parts: int
    revision: Optional[str]
    #: The ordering instant as the producer spelled it (`capturedAt` or `receivedAt`), or
    #: `None` when neither parses -- a document that cannot be ordered.
    order: Optional[str]
    deleted: bool
    #: sha256 of the canonical `data` bytes: WHICH content, for a producer that names no
    #: `revision` -- so a redelivery is the same revision and an edit is a different one.
    content_hash: str = ""

    @property
    def head_revision(self) -> str:
        """The revision a head records: the producer's, else the content hash."""
        return self.revision or self.content_hash

    @property
    def split(self) -> bool:
        return self.document_id is not None

    @property
    def document_prefix(self) -> str:
        return document_prefix(self.src, self.sid, self.key)

    @property
    def owned_prefix(self) -> str:
        """The space a write of this document enumerates and retracts under."""
        if self.split and self.sid == f"memory-{self.document_id}":
            return f"{self.src}:{self.sid}:doc:"
        return self.document_prefix

    @property
    def node_prefix(self) -> str:
        """Where THIS experience's nodes live: `…:p{part}:` for a split document."""
        return f"{self.document_prefix}p{self.part}:" if self.split else self.document_prefix

    @property
    def sibling_prefixes(self) -> List[str]:
        """The live sibling parts of this revision -- the one thing in the owned space a write
        must never retract, since each part is processed as its own experience.

        A tombstone has none, whatever `chunkCount` it carries: it deletes the whole document,
        so sparing `p1…` would leave the deleted file's other parts stored for good."""
        if not self.split or self.deleted:
            return []
        return [f"{self.document_prefix}p{i}:" for i in range(self.parts) if i != self.part]

    @property
    def experience_id(self) -> str:
        """`{sid}:doc:{key}` -- plus `:p{part}` and `@{revision[:16]}` when the producer names
        them, so two revisions (or two parts) of one document report two identities."""
        base = f"{self.sid}:doc:{self.key}"
        if self.split:
            base += f":p{self.part}"
        if self.revision:
            base += f"@{self.revision[:16]}"
        return base


def document_identity(experience: dict) -> DocumentIdentity:
    data = experience.get("data")
    fields = data if isinstance(data, dict) else {}
    part = _count(fields.get("chunkIndex"))
    parts = _count(fields.get("chunkCount"))
    part = part if part is not None and part >= 0 else 0
    parts = parts if parts is not None and parts >= 1 else 1
    return DocumentIdentity(
        src=str(experience.get("src") or "agent"),
        sid=str(experience.get("sid") or "unknown"),
        key=document_key(data),
        document_id=_string(fields.get("documentId")),
        part=part,
        # A part past its declared count is a producer bug; widening `parts` keeps the part
        # from being read as a sibling-less write that retracts its real siblings.
        parts=max(parts, part + 1),
        revision=_string(fields.get("revision")),
        order=_instant(fields.get("capturedAt")) or _instant(experience.get("receivedAt")),
        deleted=fields.get("deleted") is True,
        content_hash=hashlib.sha256(canonical_data_bytes(data)).hexdigest(),
    )
