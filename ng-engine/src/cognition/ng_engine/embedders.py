"""Deprecated offline embedder for deterministic experiments.

The default job mode, passthrough, uses vectors supplied by the caller. The optional
semantic modes load `cognition.ng_embedder` lazily. DeterministicEmbedder drops stopwords,
so its vectors differ from those of the sibling package's `hashing` embedder. Do not mix
them in one corpus.
"""
from __future__ import annotations

import hashlib
import re
import warnings as _warnings
from typing import Optional

import numpy as np

__all__ = ["DeterministicEmbedder"]

_warnings.warn(
    "cognition.ng_engine.embedders is deprecated. DeterministicEmbedder and the "
    "hashing embedder in cognition.ng_embedder produce incompatible vectors.",
    DeprecationWarning, stacklevel=2)

# This embedder uses its own tokenizer so changes to summarization never alter vectors.
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,}")
_STOP = set("the and for that this with from have has was were are but not you your our their they "
            "will can may would should into over under then when where which who what how why".split())


class DeterministicEmbedder:
    """Bag-of-hashed-tokens embedder: offline, deterministic, air-tight. Shared vocabulary =>
    positive cosine, so same-workflow experiences bond. ExpNode expects a finite unit vector."""

    def __init__(self, dim: int = 256):
        self.dim = int(dim)

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float64)
        for tok in _TOKEN.findall((text or "").lower()):
            if tok in _STOP:
                continue
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)   # hashlib: stable across processes
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0     # signed hashing reduces collisions
        return v

    def embed(self, text: str) -> Optional[np.ndarray]:
        """Unit vector, or None for empty/all-stopword text (caller skips — never a zero node)."""
        v = self._vec(text)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else None
