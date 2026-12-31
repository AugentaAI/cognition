"""Graph Laplacian — the fundamental geometric operator of the NG kernel.

Builds the Laplacian of a semantic bond graph from its weighted adjacency ``W``, in
the forms the rest of the kernel consumes. Given a symmetric, nonnegative weighted
adjacency ``W`` with weighted degrees ``d_i = sum_j w_ij``:

  - combinatorial          L      = D - W
  - symmetric normalized   L_sym  = I - D^{-1/2} W D^{-1/2}
  - random-walk            L_rw   = I - D^{-1} W   (eigenpairs recovered via L_sym)

``normalized_sym`` generalizes ``L_sym`` to a node measure ``mu_i = d_i * mass_i`` so a
per-node salience multiplier can re-weight the geometry; with ``mass=None`` it reduces
EXACTLY to the standard ``L_sym``. We always eigensolve on the symmetric form because it
is real-symmetric (stable, real spectrum); the random-walk eigenvectors used by the
diffusion map / PCCA+ are recovered downstream by the similarity transform
``psi = M^{-1/2} phi`` (same eigenvalues; see ``spectral.to_random_walk``).

Contract
--------
Input : ``w``    — an (n x n) ``scipy.sparse`` symmetric, nonnegative weighted adjacency.
        ``mass`` — (``normalized_sym`` only, optional) length-n strictly-positive
                   per-node multiplier (``m_i = 1 + beta*tanh(s_i) > 0``); ``None``
                   means uniform mass, i.e. ``mu = d``.
Output: ``degrees(w)``       -> length-n float array of weighted degrees.
        ``combinatorial(w)`` -> (n x n) CSR matrix ``L = D - W``.
        ``normalized_sym(w, mass=None)`` -> ``(L_M, mu_inv_sqrt)``: the symmetric
                   measure-weighted Laplacian (CSR) and the length-n ``M^{-1/2}`` vector
                   that ``spectral.to_random_walk`` uses to recover the random-walk
                   eigenvectors. Isolated nodes (``d_i = 0``) remain their own
                   eigenvector at eigenvalue 1.
Raises: ``ValueError`` if ``mass`` has the wrong length or any non-positive entry.
Pure  : no I/O and no global state; fully deterministic given ``w`` (and ``mass``).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def degrees(w: sp.spmatrix) -> np.ndarray:
    """Weighted degree vector d_i = sum_j w_ij."""
    return np.asarray(w.sum(axis=1)).ravel()


def combinatorial(w: sp.spmatrix) -> sp.csr_matrix:
    """L = D - W."""
    d = degrees(w)
    return (sp.diags(d) - w).tocsr()


def normalized_sym(w: sp.spmatrix, mass: np.ndarray = None):
    """Symmetric Laplacian for the generalized eigenproblem (D-W) phi = lambda M phi.

    With node measure mu_i = d_i * mass_i and M = diag(mu), the symmetric reduction is
        L_M = M^{-1/2} (D - W) M^{-1/2} = diag(d_i/mu_i) - M^{-1/2} W M^{-1/2},
    whose eigenpairs feed the diffusion map; the measure-weighted vectors are
    psi = M^{-1/2} phi (recovered in spectral.to_random_walk with the returned mu_inv_sqrt).

    `mass` is a per-node multiplier (a salience weight of the form m_i = 1 + beta*tanh(s_i)).
    mass=None (or all-ones) gives mu = d, i.e. the standard L_sym, so the
    deterministic core is recovered EXACTLY — salience only re-weights the geometry when a
    non-uniform mass is supplied (salience and decay expressed as geometry).

    Isolated nodes (d_i = 0) stay their own eigenvector at eigenvalue 1 (diag = 1), as before.
    Returns (L_M CSR, mu_inv_sqrt vector)."""
    n = w.shape[0]
    d = degrees(w)
    if mass is None:
        mass = np.ones(n, dtype=np.float64)
    else:
        mass = np.asarray(mass, dtype=np.float64).ravel()
        if mass.shape[0] != n:
            raise ValueError(f"mass length {mass.shape[0]} != n {n}")
        if np.any(mass <= 0):
            raise ValueError("mass multipliers must be positive (m_i = 1 + beta*tanh(s) > 0)")
    mu = d * mass
    with np.errstate(divide="ignore"):
        mu_inv_sqrt = np.where(mu > 0, 1.0 / np.sqrt(mu), 0.0)
        # diag = d_i / mu_i = 1/mass_i for connected nodes; isolated nodes (d=0) -> 1.
        diag = np.where(d > 0, 1.0 / mass, 1.0)
    mis = sp.diags(mu_inv_sqrt)
    l_m = sp.diags(diag) - (mis @ w @ mis)
    # Symmetrize away floating asymmetry from the triple product.
    l_m = ((l_m + l_m.transpose()) * 0.5).tocsr()
    return l_m, mu_inv_sqrt
