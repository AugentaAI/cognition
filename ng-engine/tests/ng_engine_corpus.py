"""Synthetic corpora shaped like the fold's real input, shared by the parity tests.

Real BGE-M3 claims are anisotropic (mean pairwise cosine ~0.42, one dominant common direction)
and clustered, and the store rounds every vector through float32. A test fixture that is
isotropic or float64 measures a different operator.
"""
from __future__ import annotations

import numpy as np


def clustered_unit_vectors(n: int, dim: int = 64, clusters: int = 12, seed: int = 0,
                           noise: float = 0.8, return_labels: bool = False):
    """Anisotropic clustered unit vectors, rounded through float32 as the store rounds them,
    returned as float64 holding float32-exact values (what the store hands the engine).

    The default noise gives one connected k-NN graph with mean pairwise cosine ~0.41 (LoCoMo's
    real BGE-M3 graph is connected too); `noise=0.45` separates the clusters into components.
    `return_labels` also returns each vector's planted cluster."""
    rng = np.random.default_rng(seed)
    mu = rng.standard_normal(dim)
    mu /= np.linalg.norm(mu)
    centres = rng.standard_normal((clusters, dim))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    lab = rng.integers(0, clusters, size=n)
    x = 0.75 * mu + 0.45 * centres[lab] + rng.standard_normal((n, dim)) * (noise / np.sqrt(dim))
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    return (x.astype(np.float64), lab) if return_labels else x.astype(np.float64)
