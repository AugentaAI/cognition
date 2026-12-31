"""Validate and embed text records, upsert by node ID, then optionally notify a publisher."""
from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import numpy as np

from .tokens import count_tokens, stamp

_SCOPE_SHAPE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._=-]{0,127}:[A-Za-z0-9][A-Za-z0-9._=-]{0,63}$"
)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def validate_batch(data: dict) -> Tuple[str, List[dict]]:
    """Validate the scope, node IDs, text and timestamps before embedding."""
    if not isinstance(data, dict):
        raise ValueError("batch must be an object")
    scope = data.get("scope")
    if not isinstance(scope, str) or not _SCOPE_SHAPE.fullmatch(scope):
        raise ValueError("batch.scope must be a safe orgId:workspaceId coordinate")
    nodes = data.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("batch.nodes must be a non-empty array of exp-node dicts")
    for i, n in enumerate(nodes):
        if not isinstance(n, dict) or not n.get("node_id") or not str(n.get("text") or "").strip():
            raise ValueError(f"nodes[{i}] needs node_id and non-empty text")
        if not n.get("timestamp"):
            raise ValueError(f"nodes[{i}] ({n.get('node_id')!r}) needs an ISO-8601 timestamp")
    return scope, nodes


def to_record(node: dict, embedding, scope: str, fingerprint: dict,
              embedded_at: Optional[str] = None, *, token_count: Optional[int] = None,
              token_count_source: Optional[str] = None) -> dict:
    """Build a record with a JSON-compatible embedding rounded to float32 precision.

    Token counts, when supplied, go into a copy of the metadata. The caller passes
    scope and embedder fingerprint separately to the store."""
    if token_count is not None:
        node = stamp(node, token_count, token_count_source or "unknown")
    return {
        **node,
        "embedding": np.asarray(embedding, dtype=np.float32).astype(np.float64).ravel().tolist(),
        "embeddedAt": embedded_at or _iso_now(),
    }


def embed_batch(data: dict, *, embedder, fingerprint: dict) -> Tuple[str, List[dict], List[str]]:
    """Return (scope, records, skipped) without doing any storage I/O.

    Encoders can implement embed_many for vectorized inference. Text without
    an embedding is skipped and its ID is included in the third return value."""
    scope, nodes = validate_batch(data)
    records, skipped = [], []
    texts = [n["text"] for n in nodes]
    embed_many = getattr(embedder, "embed_many", None)
    vectors = embed_many(texts) if embed_many else [embedder.embed(t) for t in texts]
    counts, source = count_tokens(embedder, texts)
    for n, v, c in zip(nodes, vectors, counts):
        if v is None:
            skipped.append(n["node_id"])
            print(f"ng-embedder: skipped {n['node_id']!r} (no embeddable tokens)", file=sys.stderr)
            continue
        records.append(to_record(n, v, scope, fingerprint, token_count=c, token_count_source=source))
    return scope, records, skipped


def process_batch(data: dict, *, embedder, fingerprint: dict, store, publisher=None) -> dict:
    """Upsert records by ID and report the IDs that were written or skipped.

    The optional publisher runs only after the store accepts a nonempty batch."""
    scope, records, skipped = embed_batch(data, embedder=embedder, fingerprint=fingerprint)
    if records:
        store.upsert_nodes(scope, records, fingerprint)
        if publisher is not None:
            publisher.publish_created(scope, [r["node_id"] for r in records])
    return {"scope": scope, "count": len(records),
            "node_ids": [r["node_id"] for r in records], "skipped": skipped,
            "embedder": fingerprint}
