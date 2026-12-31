"""Score active nodes with a blend of node and engram similarity.

The engram centroid is the normalized sum of its member vectors. A positive
alpha less than one balances the two dot products."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np


POLICY_ALPHA = 0.5


@runtime_checkable
class SimilarityKernel(Protocol):
    def score(self, query: np.ndarray, node_embedding: np.ndarray, centroid: np.ndarray) -> float:
        ...


@dataclass
class AlphaBlendedSimilarityKernel:
    """f(x_i) = alpha*(q^T x_i) + (1-alpha)*(q^T c_i). Assumes q, x_i, c_i already arrive
    unit-norm (the `Embedder` contract for q/x_i; `engram_centroids` normalizes c_i by
    construction) — a plain dot product is then exactly cosine similarity, matching the
    spec's q^T notation."""

    alpha: float

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")

    def score(self, query: np.ndarray, node_embedding: np.ndarray, centroid: np.ndarray) -> float:
        q = np.asarray(query, dtype=np.float64)
        x = np.asarray(node_embedding, dtype=np.float64)
        c = np.asarray(centroid, dtype=np.float64)
        return float(self.alpha * np.dot(q, x) + (1.0 - self.alpha) * np.dot(q, c))


def policy_kernel() -> AlphaBlendedSimilarityKernel:
    """Return a kernel that weights the node and engram equally."""
    return AlphaBlendedSimilarityKernel(alpha=POLICY_ALPHA)


def engram_centroids(nodes: Sequence[dict]) -> Dict[str, np.ndarray]:
    """{engram_id: c_k} over `nodes`, each tagged with its owning `engram_id` (per
    `stores.active_experience_nodes`). E_k is every node in `nodes` sharing that
    engram_id, so this must run over the FULL active candidate pool — a filtered subset
    would silently drop members from the sum. c_k = sum(x for x in E_k), normalized; a
    degenerate all-cancelling sum (norm 0) maps to the zero vector, which then
    contributes exactly 0 to f(x_i) via q^T c_i."""
    sums: Dict[str, np.ndarray] = {}
    for node in nodes:
        embedding = node.get("embedding")
        engram_id = node.get("engram_id")
        if not embedding or not engram_id:
            continue
        v = np.asarray(embedding, dtype=np.float64)
        sums[engram_id] = sums.get(engram_id, np.zeros_like(v)) + v
    centroids: Dict[str, np.ndarray] = {}
    for engram_id, total in sums.items():
        n = float(np.linalg.norm(total))
        centroids[engram_id] = (total / n) if n > 0 else total
    return centroids


def best_match(query_embedding: np.ndarray, nodes: Sequence[dict],
               kernel: SimilarityKernel) -> Tuple[Optional[dict], float]:
    """j = argmax over `nodes` of f(x_i); returns `(x_j's record, its score)`, or
    `(None, -inf)` if no candidate carries a usable embedding + engram_id. Ties keep the
    first-seen candidate (deterministic given `nodes`' order)."""
    centroids = engram_centroids(nodes)
    best_node: Optional[dict] = None
    best_score = float("-inf")
    for node in nodes:
        embedding = node.get("embedding")
        engram_id = node.get("engram_id")
        if not embedding or engram_id not in centroids:
            continue
        score = kernel.score(query_embedding, np.asarray(embedding, dtype=np.float64),
                              centroids[engram_id])
        if score > best_score:
            best_score = score
            best_node = node
    return best_node, best_score
