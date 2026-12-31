"""Text embedders returning a unit vector or None for empty input.

TfidfEmbedder fits a vocabulary on the supplied corpus. SentenceTransformerEmbedder
uses optional model weights. For deterministic hashing see embedding.HashingEmbedder.
The batch functions in core accept a caller-supplied embedder and store."""
from __future__ import annotations

import copy
import threading
from typing import List, Optional, Sequence

import numpy as np

__all__ = ["TfidfEmbedder", "SentenceTransformerEmbedder"]


def _unit(v: np.ndarray) -> Optional[np.ndarray]:
    v = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(v))
    return (v / n) if (n > 0 and np.isfinite(n)) else None


class TfidfEmbedder:
    """Deterministic TF-IDF embedder, fit once on a corpus. `.embed(text)` transforms one text into
    its (dense, unit-norm) TF-IDF vector; returns None for out-of-vocabulary / empty text."""

    def __init__(self, corpus: Sequence[str], max_features: int = 4096):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vec = TfidfVectorizer(max_features=max_features, stop_words="english",
                                    lowercase=True, token_pattern=r"[A-Za-z][A-Za-z0-9_]{2,}")
        self._vec.fit([c for c in corpus if c and c.strip()] or [""])

    def embed(self, text: str) -> Optional[np.ndarray]:
        row = self._vec.transform([text or ""])
        if row.nnz == 0:
            return None
        return _unit(row.toarray()[0])


class SentenceTransformerEmbedder:
    """A true semantic embedder (sentence-transformers). Lazy: the dependency is only required if
    this class is actually instantiated. Deterministic given the model weights."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as e:                       # pragma: no cover - env-dependent
            raise RuntimeError("SentenceTransformerEmbedder needs `pip install sentence-transformers`"
                               ) from e
        self._model = SentenceTransformer(model_name)
        # Fast tokenizers mutate truncation settings. Isolate counting from encoding.
        self._counter = copy.deepcopy(self._model.tokenizer)
        self._encode_lock = threading.Lock()
        self._count_lock = threading.Lock()
        self.model_name = model_name

    @property
    def token_count_source(self) -> str:
        """What `count_tokens` counted with, stamped beside every node's `token_count`."""
        return f"tokenizer:{self.model_name}"

    def count_tokens(self, texts: List[str]) -> List[int]:
        """Each text's length in the model's own tokens: no special tokens, and NO
        truncation, so a text longer than the model's window counts as its full length. The count
        sizes membranes for synthesis, which sees the whole text, not the embedding window."""
        with self._count_lock:
            enc = self._counter(list(texts), add_special_tokens=False, truncation=False,
                                verbose=False)
        return [len(ids) for ids in enc["input_ids"]]

    def embed(self, text: str) -> Optional[np.ndarray]:
        if not (text or "").strip():
            return None
        with self._encode_lock:
            v = self._model.encode(text, normalize_embeddings=False, show_progress_bar=False)
        return _unit(np.asarray(v, dtype=np.float64))

    def embed_many(self, texts: List[str]) -> List[Optional[np.ndarray]]:
        with self._encode_lock:
            vs = self._model.encode(list(texts), normalize_embeddings=False, show_progress_bar=False)
        return [_unit(np.asarray(v, dtype=np.float64)) for v in vs]
