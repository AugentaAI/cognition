"""Token volume: how much claim text a membrane, or an engram, holds.

The writer can stamp `metadata.token_count` at write time with the embedder's tokenizer
(`cognition.ng_embedder.tokens`). A missing or invalid stamp falls back to ceil(len(text) / 3.5).

`member_token_volume` is the sum over the engram's members,
excluding the engram's own summary. The capped consolidation stage caps a membrane by the same sum.
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping

#: Characters per token for the fallback estimate. MUST equal
#: `cognition.ng_embedder.tokens.CHARS_PER_TOKEN`.
CHARS_PER_TOKEN = 3.5


def token_count_of(node) -> int:
    """The node's stamped `metadata.token_count` when it is a positive int (a bool is not), else
    ceil(len(text) / 3.5), at least 1. Works on an `ExpNode` or a record dict."""
    metadata = getattr(node, "metadata", None)
    if metadata is None and isinstance(node, Mapping):
        metadata = node.get("metadata")
    stamped = (metadata or {}).get("token_count")
    if isinstance(stamped, int) and not isinstance(stamped, bool) and stamped >= 1:
        return stamped
    text = getattr(node, "text", None)
    if text is None and isinstance(node, Mapping):
        text = node.get("text")
    return max(1, math.ceil(len(text or "") / CHARS_PER_TOKEN))


def member_token_volume(member_ids: Iterable[str], nodes: Mapping[str, object]) -> int:
    """Σ `token_count_of` over the members found in `nodes`. A member that is not there (cold, or
    gone) contributes nothing: the volume describes what the engram holds now."""
    return sum(token_count_of(nodes[m]) for m in member_ids if m in nodes)
