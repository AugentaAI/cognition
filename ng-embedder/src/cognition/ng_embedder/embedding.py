"""Resolve an embedder and its (kind, model, dim) fingerprint from the environment.

The default hashing encoder is deterministic across processes and batches.
Other encoders require the corresponding optional dependencies."""
from __future__ import annotations

import hashlib
import os
import re
from typing import Optional, Tuple

import numpy as np

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,}")

DEFAULT_HASHING_DIM = 256
_ST_MODELS = {"bge-m3": "BAAI/bge-m3", "minilm": "all-MiniLM-L6-v2"}


class HashingEmbedder:
    """Signed bag-of-hashed-tokens: the local/CI embedder. Unit vector or None for
    empty/token-free text (the caller skips — an all-zero embedding never reaches the store)."""

    def __init__(self, dim: int = DEFAULT_HASHING_DIM):
        self.dim = int(dim)

    def embed(self, text: str) -> Optional[np.ndarray]:
        v = np.zeros(self.dim, dtype=np.float64)
        for tok in _TOKEN.findall((text or "").lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)   # hashlib: stable across processes
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else None


def resolve_embedder() -> Tuple[object, dict]:
    """(embedder, fingerprint) from the environment.

    NG_EMBEDDER: "hashing" (default) | "bge-m3" | "minilm" | "sentence-transformer"
    NG_EMBEDDER_MODEL: explicit model name for the sentence-transformer kinds
    NG_EMBEDDER_DIM: hashing dimension override
    """
    kind = (os.getenv("NG_EMBEDDER") or "hashing").strip().lower()
    if kind == "hashing":
        dim = int(os.getenv("NG_EMBEDDER_DIM") or DEFAULT_HASHING_DIM)
        emb = HashingEmbedder(dim)
        return emb, {"kind": "hashing", "model": f"md5-signed-bag-{dim}", "dim": dim}
    if kind in ("bge-m3", "minilm", "sentence-transformer"):
        model = os.getenv("NG_EMBEDDER_MODEL") or _ST_MODELS.get(kind, "BAAI/bge-m3")
        if kind == "bge-m3" and model.lower() != "baai/bge-m3":
            raise ValueError("bge-m3 requires the BAAI/bge-m3 remote model")
        if model.lower() == "baai/bge-m3":
            from .remote import resolve_bge_m3
            embedder, fingerprint = resolve_bge_m3()
            fingerprint["kind"] = kind
            return embedder, fingerprint
        from . import SentenceTransformerEmbedder                       # other explicit models
        emb = SentenceTransformerEmbedder(model)
        probe = emb.embed("dimension probe")                            # models don't self-report
        if probe is None:                                               # pragma: no cover
            raise RuntimeError(f"embedder {model!r} produced no vector for the probe text")
        return emb, {"kind": kind, "model": model, "dim": int(probe.shape[0])}
    raise ValueError(f"unknown NG_EMBEDDER kind {kind!r}")
