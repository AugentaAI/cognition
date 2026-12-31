"""Frozen float64 kNN reference for parity tests.

Use scikit-learn’s brute-force cosine NearestNeighbors with union-by-maximum
symmetrization, independent of the engine's bucket implementation.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors


def reference_build_weights(
    embeddings: np.ndarray,
    k: int = 10,
    kernel: str = "gaussian",
    sigma_scale: int = 7,
    srit_gamma: float = 0.0,
    srit_novelty: Optional[np.ndarray] = None,
) -> sp.csr_matrix:
    x = np.asarray(embeddings, dtype=np.float64)
    n = x.shape[0]
    if n <= 1:
        return sp.csr_matrix((n, n), dtype=np.float64)

    n_neighbors = min(k + 1, n)  # +1 because the nearest neighbor is the point itself
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    nn.fit(x)
    cos_dist, idx = nn.kneighbors(x)  # cos_dist in [0,2]; idx[:,0] == self

    euc2 = 2.0 * np.clip(cos_dist, 0.0, 2.0)
    s = min(sigma_scale, n_neighbors - 1)
    sigma = np.sqrt(euc2[:, s]) if s >= 1 else np.ones(n)
    sigma = np.where(sigma > 1e-12, sigma, 1.0)

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for i in range(n):
        for col in range(1, n_neighbors):
            j = int(idx[i, col])
            if j == i:
                continue
            if kernel == "gaussian":
                w = float(np.exp(-euc2[i, col] / (sigma[i] * sigma[j])))
            elif kernel == "cosine":
                w = float(max(0.0, 1.0 - cos_dist[i, col]))
            else:
                raise ValueError(f"unknown kernel {kernel!r}")
            if srit_gamma > 0.0 and srit_novelty is not None:
                novelty = float(srit_novelty[i] * srit_novelty[j])
                w *= novelty ** srit_gamma
            if w > 0.0:
                rows.append(i)
                cols.append(j)
                vals.append(w)

    a = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    w = a.maximum(a.transpose()).tocsr()
    w.eliminate_zeros()
    return w


def reference_neighbours(embeddings: np.ndarray, k: int):
    """The same float64 sklearn search, as (idx, sim) rows with the old self-skip: column 0 and
    any column equal to the row are dropped. Rows are padded (-1, -inf) if that left fewer."""
    x = np.asarray(embeddings, dtype=np.float64)
    n = x.shape[0]
    kk = min(k, max(n - 1, 0))
    idx = np.full((n, kk), -1, dtype=np.int64)
    sim = np.full((n, kk), -np.inf)
    if kk == 0:
        return idx, sim
    nn = NearestNeighbors(n_neighbors=kk + 1, metric="cosine").fit(x)
    cos_dist, nbr = nn.kneighbors(x)
    for i in range(n):
        got = [(int(j), 1.0 - float(d)) for j, d in zip(nbr[i, 1:], cos_dist[i, 1:]) if j != i]
        for c, (j, s) in enumerate(got[:kk]):
            idx[i, c], sim[i, c] = j, s
    return idx, sim


class ReferenceBuckets:
    """`KnnBuckets`' interface over the float64 sklearn search, recomputing everything on every
    refresh -- the reference kNN, for parity tests that patch it in."""

    def __init__(self, width: int):
        self.width, self.n, self._x = int(width), 0, None

    def append(self, count: int = 1) -> None:
        self.n += int(count)

    def compact(self, keep) -> None:
        self.n = len(keep)

    def refresh(self, x, k, *, incremental: bool = True, block: int = 1024) -> dict:
        self._x, self._k, self.n = np.asarray(x, dtype=np.float64), int(k), len(x)
        return {"mode": "full", "rows": self.n}

    def neighbours(self, k):
        return reference_neighbours(self._x, k)

    def to_dict(self) -> dict:
        return {"width": self.width, "depth": [0] * self.n, "rows": [[]] * self.n,
                "sims": [[]] * self.n}
