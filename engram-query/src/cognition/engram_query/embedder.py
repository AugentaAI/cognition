"""Build query embedders compatible with a corpus.

The deterministic and hashing modes run offline. They use distinct feature
spaces even at the same dimension because only the former drops stopwords.
Use the same kind and model for indexing and querying."""
from __future__ import annotations

from typing import Optional, Protocol, Tuple, runtime_checkable

import numpy as np

#: The offline kinds' default width. Both `DeterministicEmbedder` and `HashingEmbedder` default
#: to it, and `ng_embedder.embedding.DEFAULT_HASHING_DIM` is the write path's copy of the same
#: number — kept as a local constant rather than imported, because importing it would make the
#: optional `ng_embedder` a hard dependency for the one kind that has no dependencies at all.
DEFAULT_OFFLINE_DIM = 256

_ST_MODELS = {"bge-m3": "BAAI/bge-m3", "minilm": "all-MiniLM-L6-v2"}
_ST_KINDS = ("bge-m3", "minilm", "sentence-transformer")

#: The offline kinds' model names. `hashing` MUST match the write path's
#: (`f"md5-signed-bag-{dim}"`) so a locally-written corpus is readable; `deterministic` MUST NOT,
#: because it is a different embedder — see the module docstring.
_OFFLINE_MODELS = {
    "hashing": "md5-signed-bag-{dim}",
    "deterministic": "md5-signed-bag-stopfiltered-{dim}",
}


@runtime_checkable
class Embedder(Protocol):
    def embed(self, text: str) -> Optional[np.ndarray]:
        ...


def resolve_embedder(spec: Optional[dict] = None) -> Embedder:
    """Build the requested query embedder. The default kind is bge-m3."""
    return resolve_embedder_with_fingerprint(spec)[0]


def resolve_embedder_with_fingerprint(spec: Optional[dict] = None) -> Tuple[Embedder, dict]:
    """Return the embedder and its kind, model and dimensionality."""
    spec = spec or {"kind": "bge-m3"}
    kind = spec.get("kind", "bge-m3")

    if kind in _OFFLINE_MODELS:
        dim = int(spec.get("dim", DEFAULT_OFFLINE_DIM))
        if kind == "deterministic":
            try:
                from cognition.ng_engine.embedders import DeterministicEmbedder
            except ImportError as e:                               # pragma: no cover
                raise ImportError(
                    "the 'deterministic' embedder kind needs cognition.ng_engine: install "
                    "the ng-engine package in this repository."
                ) from e
            embedder: Embedder = DeterministicEmbedder(dim=dim)
        else:
            # Lazy, exactly like the st kinds below: `ng_embedder` is an optional dependency.
            # This import costs numpy and nothing else (the sharp embedders in that package's
            # `__init__` defer sentence-transformers until one is CONSTRUCTED), so the offline
            # path stays weight-free — but it is still an import a bare install may not satisfy.
            from cognition.ng_embedder.embedding import HashingEmbedder
            embedder = HashingEmbedder(dim=dim)
        return embedder, {"kind": kind, "model": _OFFLINE_MODELS[kind].format(dim=dim),
                          "dim": dim}

    if kind in _ST_KINDS:
        model = spec.get("model") or _ST_MODELS.get(kind, "BAAI/bge-m3")
        if kind == "bge-m3" and model.lower() != "baai/bge-m3":
            raise ValueError("bge-m3 requires the BAAI/bge-m3 remote model")
        if model.lower() == "baai/bge-m3":
            from cognition.ng_embedder.remote import resolve_bge_m3
            embedder, fingerprint = resolve_bge_m3()
            fingerprint["kind"] = kind
            return embedder, fingerprint
        from cognition.ng_embedder import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder(model)
        # Models do not self-report their width, so probe — the same thing the write path does
        # to build ITS fingerprint. The weights are already resident by this point, so the cost
        # is one forward pass at startup, not per query.
        probe = embedder.embed("dimension probe")
        if probe is None:                                          # pragma: no cover
            raise RuntimeError(f"embedder {model!r} produced no vector for the probe text")
        return embedder, {"kind": kind, "model": model, "dim": int(probe.shape[0])}

    raise ValueError(f"unknown embedder kind {kind!r}")


def fingerprints_match(corpus: Optional[dict], query: Optional[dict]) -> bool:
    """Compare known fingerprints. A missing fingerprint leaves compatibility unknown."""
    if not corpus or not query:
        return True
    return dict(corpus) == dict(query)
