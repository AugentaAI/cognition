"""Weighted adjacency W of the semantic bond graph.

Builds the sparse affinity matrix the Laplacian is formed from. Topology is
parameter-free cosine k-NN; edge *weights* are the modeling choice that shapes the
Laplacian spectrum:

  - kernel="cosine" (the NGConfig default): w_ij = max(0, <x_i, x_j>) (negatives clamped
    for PSD). One interpretable bond semantics everywhere: a bond's weight is the cosine
    alignment of its endpoints, the same number the novelty gate and the `min_semantic`
    spark-bonding floor compare against.
  - kernel="gaussian" (selected by config; used for kernel-sensitivity ablations):
    self-tuned RBF on the sphere,
        w_ij = exp(-||x_i - x_j||^2 / (sigma_i * sigma_j)),
    sigma_i = Euclidean distance to i's `sigma_scale`-th neighbor (Zelnik-Manor).
    This is the affinity the Laplace-Beltrami / diffusion-maps theory assumes and it
    guarantees strictly positive weights -> a valid (PSD) weighted Laplacian.

NOTE: `build_weights`' own signature defaults (kernel="gaussian", sigma_scale=7) are NOT the
shipped defaults — the pipeline always passes cfg.kernel / cfg.sigma_scale explicitly, so
NGConfig ("cosine", sigma_scale=2) is the authority on what actually runs.

Symmetrization is union-with-max. An optional SRIT edge factor (1 - kappa)^gamma is
wired but defaults OFF (gamma=0); the deterministic core does not depend on it.

Contract
--------
Input : `embeddings`   — (n, d) L2-normalized row vectors.
        `k`            — neighbors per node (cosine k-NN topology).
        `kernel`       — "cosine" (clipped cosine, the shipped default) or "gaussian"
                         (self-tuned RBF, selected by config for kernel-sensitivity ablations).
        `sigma_scale`  — which neighbor sets the local RBF bandwidth sigma_i.
        `srit_gamma`   — exponent on the optional per-node novelty edge factor; 0.0 => off.
        `srit_novelty` — optional length-n novelty s_i in [0,1] (used only if gamma>0).
Output: `build_weights(...)` -> a symmetric, nonnegative CSR adjacency W (n x n) with a
        zero diagonal (self-edges dropped). n <= 1 yields an empty (n x n) matrix.
        `shared_neighbour_factor(neighbours, a, b, k, floor)` -> per-pair SNN factor in
        [floor, 1] for opt-in bond reweighting.
Raises: ValueError on an unknown `kernel`.
Pure  : deterministic given `embeddings` and parameters -- neighbours come from
        `knn.topk_symmetric`, an exact top-k under a strict total order (similarity, then row);
        no I/O or global state. The reference implementation in tests/ng_engine_reference_knn.py
        uses scikit-learn's brute-force cosine NearestNeighbors for comparison.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp

from .knn import topk_symmetric


def build_weights(
    embeddings: np.ndarray,
    k: int = 10,
    kernel: str = "gaussian",
    sigma_scale: int = 7,
    srit_gamma: float = 0.0,
    srit_novelty: Optional[np.ndarray] = None,
) -> sp.csr_matrix:
    """Return a symmetric, nonnegative CSR adjacency W (n x n), zero diagonal.

    embeddings   : (n, d) L2-normalized row vectors.
    k            : neighbors per node (cosine k-NN topology).
    kernel       : "gaussian" (self-tuned RBF) or "cosine".
    sigma_scale  : which neighbor sets the local bandwidth sigma_i (Zelnik-Manor).
    srit_gamma   : exponent on the per-node novelty edge factor; 0.0 => disabled.
    srit_novelty : optional length-n novelty s_i in [0,1] (only used if gamma>0).
    """
    # Similarities in float32, the engine's embedding dtype (`contract.EMBEDDING_DTYPE`; the kernel
    # does not import the contract). The weights W below stay float64.
    x = np.asarray(embeddings, dtype=np.float32)
    n = x.shape[0]
    if n <= 1:
        return sp.csr_matrix((n, n), dtype=np.float64)
    if kernel not in ("cosine", "gaussian"):
        raise ValueError(f"unknown kernel {kernel!r}")
    # Each row's k best neighbours by inner product (= cosine on unit rows), best first, self
    # excluded by index; see `knn.topk_symmetric`.
    idx, sim = topk_symmetric(x, k)
    return weights_from_neighbours(idx, sim, kernel=kernel, sigma_scale=sigma_scale,
                                   srit_gamma=srit_gamma, srit_novelty=srit_novelty)


def weights_from_neighbours(
    idx: np.ndarray,
    sim: np.ndarray,
    kernel: str = "gaussian",
    sigma_scale: int = 7,
    srit_gamma: float = 0.0,
    srit_novelty: Optional[np.ndarray] = None,
) -> sp.csr_matrix:
    """W from each row's neighbours `idx` and their similarities `sim` (n x k, best first) -- the
    half of `build_weights` after the kNN search, so the fold can feed it the persistent buckets
    of `knn.KnnBuckets` instead of searching again."""
    if kernel not in ("cosine", "gaussian"):
        raise ValueError(f"unknown kernel {kernel!r}")
    n, kk = idx.shape
    if n <= 1 or kk == 0:
        return sp.csr_matrix((n, n), dtype=np.float64)
    sim = np.asarray(sim, dtype=np.float64)

    if kernel == "cosine":
        w = np.maximum(sim, 0.0)                                      # max(0, <xi,xj>)
    else:
        # Euclidean distances on the unit sphere: ||u-v||^2 = 2*(1 - cos).
        euc2 = 2.0 * np.clip(1.0 - sim, 0.0, 2.0)
        # Self-tuned local bandwidth: distance to the sigma_scale-th neighbour (1-based).
        s = min(sigma_scale, kk)
        sigma = np.sqrt(euc2[:, s - 1]) if s >= 1 else np.ones(n)
        sigma = np.where(sigma > 1e-12, sigma, 1.0)
        w = np.exp(-euc2 / (sigma[:, None] * sigma[idx]))
    if srit_gamma > 0.0 and srit_novelty is not None:
        novelty = np.asarray(srit_novelty, dtype=np.float64)
        w = w * (novelty[:, None] * novelty[idx]) ** srit_gamma

    rows = np.repeat(np.arange(n), kk)
    keep = w.ravel() > 0.0
    a = sp.csr_matrix((w.ravel()[keep], (rows[keep], idx.ravel()[keep])), shape=(n, n),
                      dtype=np.float64)
    # Union-with-max symmetrization (an edge survives if either endpoint listed it).
    w = a.maximum(a.transpose()).tocsr()  # diagonal already zero (self excluded)
    w.eliminate_zeros()
    return w


def shared_neighbour_factor(neighbours: np.ndarray, a: np.ndarray, b: np.ndarray, k: int,
                            floor: float) -> np.ndarray:
    """Shared-nearest-neighbour factor of each pair (a[i], b[i]): max(floor, |N_k(a) & N_k(b)| / k).

    `neighbours` is (n, >= k) row positions, best first, -1 for an empty slot; only the first `k`
    columns are read. N_k(i) excludes i itself, so the overlap counts THIRD parties the two
    endpoints both rank among their k nearest -- a bond between two nodes that see the same
    neighbourhood keeps its weight, one between two that do not is suppressed toward `floor`.

    Two nodes with high cosine similarity can have disjoint neighbourhoods. The factor
    suppresses these edges, which can change the partition (see `NGConfig.snn_k`).

    With a zero floor, a node with no overlap along any edge is isolated in W_eff and
    belongs to no engram. A positive floor preserves the original graph's connectivity.

    Symmetric in (a, b) and in [floor, 1], so multiplying it into a symmetric nonnegative W keeps
    the Laplacian PSD. Pure and deterministic.
    """
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if a.shape != b.shape:
        raise ValueError("pair endpoints must have one shape")
    if k < 1:
        raise ValueError("k must be >= 1")
    if not (0.0 <= floor <= 1.0):
        raise ValueError("floor must lie in [0, 1]")
    if a.size == 0:
        return np.zeros(0, dtype=np.float64)
    nb = np.asarray(neighbours, dtype=np.int64)[:, :k]
    n = nb.shape[0]
    filled = nb >= 0
    rows = np.repeat(np.arange(n), nb.shape[1])[filled.ravel()]
    inc = sp.csr_matrix((np.ones(rows.size), (rows, nb.ravel()[filled.ravel()])), shape=(n, n))
    inc.data[:] = 1.0                    # a repeated slot is one neighbour, not two
    overlap = np.asarray(inc[a].multiply(inc[b]).sum(axis=1)).ravel()
    return np.maximum(float(floor), overlap / float(k))
