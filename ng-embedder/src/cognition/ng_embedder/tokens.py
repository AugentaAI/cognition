"""Count tokens in the full text of each node and record the source of the count.

Use the encoder's tokenizer when available. The offline fallback divides
the character count by 3.5 and rounds up, as in cognition.ng_engine.volume."""
from __future__ import annotations

import math
import os
from typing import Callable, List, Optional, Sequence, Tuple

CHARS_PER_TOKEN = 3.5
ESTIMATE_SOURCE = "estimate:chars/3.5"


def estimate_token_count(text: str) -> int:
    """ceil(len(text) / 3.5), at least 1 for any non-empty text (0 for empty)."""
    n = len(text or "")
    return max(1, math.ceil(n / CHARS_PER_TOKEN)) if n else 0


def count_tokens(embedder, texts: Sequence[str]) -> Tuple[List[int], str]:
    """`(counts, source)` for `texts`: the embedder's tokenizer when it has one, else the estimate."""
    counter = getattr(embedder, "count_tokens", None)
    if counter is not None:
        counts = [int(c) for c in counter(list(texts))]
        if len(counts) != len(texts):
            raise ValueError(f"count_tokens returned {len(counts)} counts for {len(texts)} texts")
        return counts, str(getattr(embedder, "token_count_source", "tokenizer"))
    return [estimate_token_count(t) for t in texts], ESTIMATE_SOURCE


def stamped_count(metadata) -> Optional[int]:
    """The usable `token_count` a node's metadata carries -- a positive int, and a bool is not one
    -- else None. The engine reads a stamp by the same rule (`ng_engine.volume.token_count_of`)."""
    value = (metadata or {}).get("token_count") if isinstance(metadata, dict) else None
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return None


def tokenizer_counter(model: str) -> Callable[[Sequence[str]], List[int]]:
    """Count untruncated tokens without special tokens or model weights."""
    from transformers import AutoTokenizer                      # lazy: the st extra brings it
    tokenizer = AutoTokenizer.from_pretrained(model)

    def count(texts: Sequence[str]) -> List[int]:
        enc = tokenizer(list(texts), add_special_tokens=False, truncation=False, verbose=False)
        return [len(ids) for ids in enc["input_ids"]]
    return count


def counter_from_env() -> Tuple[Callable[[Sequence[str]], List[int]], str]:
    """`(count, source)` for the embedder `NG_EMBEDDER` names (`embedding.resolve_embedder`'s
    environment): the model's tokenizer for a sentence-transformer kind, the estimate for the
    hashing stand-in. The pair the write path would stamp, from the same settings."""
    from .embedding import _ST_MODELS
    kind = (os.getenv("NG_EMBEDDER") or "hashing").strip().lower()
    if kind == "hashing":
        return (lambda texts: [estimate_token_count(t) for t in texts]), ESTIMATE_SOURCE
    if kind in ("bge-m3", "minilm", "sentence-transformer"):
        model = os.getenv("NG_EMBEDDER_MODEL") or _ST_MODELS.get(kind, "BAAI/bge-m3")
        return tokenizer_counter(model), f"tokenizer:{model}"
    raise ValueError(f"unknown NG_EMBEDDER kind {kind!r}")


def stamp(node: dict, token_count: int, source: str) -> dict:
    """A COPY of `node` whose inner `metadata` carries `token_count` and `token_count_source`.

    Neither the node nor its metadata dict is mutated: the caller's node may be reused (a document
    is embedded once and written in batches) and must not change underneath it."""
    metadata = dict(node.get("metadata") or {})
    metadata["token_count"] = int(token_count)
    metadata["token_count_source"] = source
    return {**node, "metadata": metadata}
