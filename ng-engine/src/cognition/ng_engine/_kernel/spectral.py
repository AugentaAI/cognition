"""Smallest eigenpairs of the symmetric Laplacian L_sym, with deterministic canonicalization.

Solves the bottom of L_sym's spectrum — the low-eigenvalue eigenpairs the diffusion map /
PCCA+ consume — and pins the result to a byte-stable canonical form, then optionally maps
the eigenvectors to the random-walk basis for the membrane extractor.

Numerical scheme (dual, by size):
  - n <= dense_crossover (default `DENSE_CROSSOVER` = 256): dense numpy.linalg.eigh — exact,
    fully deterministic, and cheap at this size. It computes the WHOLE spectrum, O(n^3) time and
    O(n^2) memory, to keep m values. The crossover is tested against dense solutions
    in `test_spectral_crossover`.
  - n  > dense_crossover: scipy.sparse.linalg.eigsh, on a LADDER of schemes tried in order.
    All of them target the same wanted end of the spectrum; plain which="SM" is not among
    them because Lanczos converges poorly to interior eigenvalues.
      1. SPECTRUM FLIP (the fast path): eigsh(ub*I - L, which="LM"), where `ub` is a
         rigorous Gershgorin upper bound. L's smallest eigenvalues become the flipped
         matrix's largest, so Lanczos is working at the end it is strongest at, and the
         solve needs only matrix-vector products — no factorization of L at all.
      2. SHIFT-INVERT (the fallback): sigma=0, which="LM" on (L - sigma I)^{-1}. Reaches
         the same eigenpairs, but FACTORIZES L to do it; that factorization (SuperLU
         `gstrf`) profiled at 18% of a whole fold, which is why (1) is tried first.
         Singular-factor cases fall back to a tiny negative shift and finally to dense eigh
         when its working-set estimate fits the allocation budget.
    A fixed starting vector v0 (normalized ones) makes ARPACK reproducible on every rung.
    Any failure on rung 1 falls through to rung 2, so the flip can only be faster or
    equal, never less robust. MEASURED on k-NN Laplacians matching this engine's bond
    topology (m=11): the flip agrees with dense eigh to 3e-14 absolute (shift-invert:
    2e-15), leaves a residual ||L v - lambda v|| of 3e-15, reproduces the membrane
    partition node-for-node, and runs 0.09s against shift-invert's 3.5s at n=4096.

DISCONNECTED GRAPHS ARE SOLVED PER COMPONENT, and that is a correctness requirement rather than
an optimization. A Laplacian with `c` connected components has a null space of dimension `c`, and
a Krylov method started from ONE vector recovers at most one direction per DISTINCT eigenvalue —
so shift-invert cannot resolve a multi-dimensional null space at all, at any tolerance or shift.
It silently fills the remaining slots with the next eigenvalues it does find. Measured on this
engine's own operators before the fix: 40 disconnected cliques (n=1200) returned a bottom-32 with
max error 1.03e+00, and the membrane extractor's 6-dimensional low subspace at n=1500 with 5
components shared only 2 of its 6 dimensions with the true one.

The spectrum of a block-diagonal operator is the union of its blocks' spectra and each component
is connected, so every block's null space is 1-D and ARPACK is well-behaved on it. Blocks of size
one are read straight off the diagonal, which is also what makes this correct for BOTH operators
in this package without knowing which it was handed: `heat.normalized_laplacian_sym` zeroes an
isolated node's row AND column (eigenvalue 0), while `laplacian.normalized_sym` keeps its diagonal
at 1 (eigenvalue 1). Taking `L[i,i]` gets each right.

Eigenvectors are ambiguous up to (i) a sign and (ii) an arbitrary orthonormal basis
within a degenerate eigenspace. `canonicalize` removes both so runs are byte-stable:
  - sign: make the largest-|.| component of each vector positive (ties -> first index);
  - degeneracy: vectors whose eigenvalues coincide within `degen_tol` are re-expressed
    in a deterministic basis via a pivoted QR before sign-fixing.

Contract
--------
Input : `l_sym`          — (n x n) symmetric PSD Laplacian (scipy.sparse or dense).
        `m`              — number of smallest eigenpairs wanted (clamped to [1, n]).
        `dense_crossover`— size threshold selecting dense eigh vs the ARPACK ladder
                           (default `DENSE_CROSSOVER`).
        `to_random_walk` also takes `d_inv_sqrt` — the length-n M^{-1/2} vector returned
        by `laplacian.normalized_sym`.
Output: `smallest_eigpairs(l_sym, m, ...)` -> `(vals, vecs)`: ascending eigenvalues
        (tiny round-off negatives clamped to 0) and canonicalized eigenvectors as the
        columns of an (n x min(m, n)) array.
        `canonicalize(vals, vecs)` -> the same pair in canonical sign + degenerate-basis form.
        `to_random_walk(vecs_sym, d_inv_sqrt)` -> random-walk eigenvectors psi = D^{-1/2} phi
        (same eigenvalues; the lambda=0 mode becomes the constant vector), sign-canonicalized.
Pure  : deterministic numerical results given the inputs — every completed solver path (dense eigh, the fixed-v0 ARPACK
        spectrum flip, shift-invert, and the singular-factor fallbacks) yields a
        reproducible result; no data-store or model I/O. The process allocation budget may
        refuse an oversized dense solve before materializing its matrix.
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

#: Largest n solved by dense `eigh`; above it the ARPACK ladder runs. One constant rather than a
#: literal in the signature so tests and benchmarks can name the regime they mean to exercise.
DENSE_CROSSOVER = 256


class SpectralMemoryLimit(MemoryError):
    """A dense solver would exceed its allocation budget; no matrix was materialized."""


def _dense_eigpairs(matrix, m):
    # Input, symmetrization, eigenvectors and LAPACK scratch coexist. This is an
    # allocation guard, not a promise that all other stages fit the container.
    budget = int(os.environ.get("AUGENTA_DENSE_EIG_MAX_BYTES", str(256 * 1024**2)))
    if budget <= 0:
        raise ValueError("AUGENTA_DENSE_EIG_MAX_BYTES must be positive")
    if int(matrix.shape[0]) ** 2 * 8 * 8 > budget:
        raise SpectralMemoryLimit("dense eigensolver allocation budget exceeded")
    a = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)
    a = 0.5 * (a + a.T)
    w, v = np.linalg.eigh(a)
    return w[:m], v[:, :m]


def canonicalize(vals: np.ndarray, vecs: np.ndarray, degen_tol: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    """Return (vals, vecs) in a deterministic canonical form (see module docstring)."""
    vals = np.asarray(vals, dtype=np.float64)
    vecs = np.asarray(vecs, dtype=np.float64).copy()
    n, m = vecs.shape

    # Group columns by (near-)equal eigenvalue and canonicalize each degenerate block.
    i = 0
    while i < m:
        j = i + 1
        while j < m and abs(vals[j] - vals[i]) <= degen_tol:
            j += 1
        if j - i > 1:  # degenerate block columns [i, j)
            block = vecs[:, i:j]
            # Deterministic orthonormal basis: column-pivoted QR of the block.
            q, _ = np.linalg.qr(block)
            vecs[:, i:j] = q[:, : (j - i)]
        i = j

    # Sign canonicalization: largest-magnitude entry positive (deterministic tie-break).
    for c in range(m):
        col = vecs[:, c]
        k = int(np.argmax(np.abs(col)))  # argmax returns the FIRST max on ties
        if col[k] < 0 or (col[k] == 0.0 and np.any(col)):
            # if the pivot is exactly 0 but vector nonzero, flip on first nonzero sign
            if col[k] < 0:
                vecs[:, c] = -col
            else:
                nz = np.flatnonzero(col)
                if nz.size and col[nz[0]] < 0:
                    vecs[:, c] = -col
    return vals, vecs


def _components(l_sym) -> Optional[np.ndarray]:
    """Component labels if `l_sym` is disconnected, else None (so the caller keeps the fast path).

    The diagonal is NOT stripped, and does not need to be: a diagonal entry is a self-edge, and a
    self-edge never joins two components, so `connected_components` returns identical labels with
    or without it. Stripping it cost a `tolil()` round trip -- which allocates one Python list per
    ROW -- measured 22-27x the whole rest of this function at n = 5k..100k, for labels verified
    identical on every fixture in test_ng_heat.py.

    `!= 0` compares VALUES, and that is load-bearing rather than decorative: `connected_components`
    walks the STRUCTURE, so a stored 0.0 is an edge to it and would fuse the two components it sits
    between. Nothing in `heat` currently stores one (scipy prunes them out of `keep @ L @ keep`, so
    an isolated row comes back structurally empty), but the guarantee belongs to this function, not
    to a caller's assembly order.
    """
    a = sp.csr_matrix(l_sym) if sp.issparse(l_sym) else sp.csr_matrix(np.asarray(l_sym))
    ncomp, labels = sp.csgraph.connected_components(a != 0, directed=False)
    return None if ncomp <= 1 else labels


def _group_by_label(labels: np.ndarray) -> List[np.ndarray]:
    """Row indices per component label, ascending by label and ascending within each.

    One argsort rather than `flatnonzero(labels == c)` per label: that scans all n labels once
    per component, so a graph of mostly-isolated nodes (the shape `heat` produces -- every
    degree-0 node is its own component) pays O(n*c). Measured 2.0s vs 0.03s at n=120k / c=110k,
    and the gap grows; the per-label scan only looks free while `labels` still fits in cache.

    `connected_components` labels are dense over [0, ncomp), so the sorted split yields the
    groups already in ascending label order -- which is the order the caller's stable tie-break
    depends on.
    """
    order = np.argsort(labels, kind="stable")          # stable: ascending rows within a label
    bounds = np.flatnonzero(np.diff(labels[order])) + 1
    return np.split(order, bounds)


def _eigpairs_by_component(l_sym, m: int, labels: np.ndarray, dense_crossover: int,
                           tol: float, maxiter: int,
                           ncv: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Bottom-m eigenpairs of a block-diagonal operator, solved block by block.

    Each block contributes at most m candidates (no block can supply more of the global bottom m
    than that), they are pooled, and the m smallest win. Ties are resolved by a STABLE sort over
    blocks visited in ascending label order, so the result is deterministic.
    """
    csr = sp.csr_matrix(l_sym) if sp.issparse(l_sym) else sp.csr_matrix(np.asarray(l_sym))
    diag = csr.diagonal()
    cand: List[Tuple[float, np.ndarray, np.ndarray]] = []      # (value, rows, local vector)
    for idx in _group_by_label(labels):                        # ascending label order
        if idx.size == 1:
            # Read off the diagonal: heat's zeroed isolated node gives 0, the spectral
            # Laplacian's diag-1 isolated node gives 1. Its eigenvector is that basis vector.
            cand.append((float(diag[idx[0]]), idx, np.ones(1)))
            continue
        sub = csr[idx][:, idx]
        k = min(m, idx.size)
        wc, vc = smallest_eigpairs(sub, k, dense_crossover=dense_crossover,
                                   tol=tol, maxiter=maxiter, ncv=ncv)
        for j in range(len(wc)):
            cand.append((float(wc[j]), idx, np.asarray(vc[:, j], dtype=np.float64)))
    vals_all = np.array([c[0] for c in cand], dtype=np.float64)
    order = np.argsort(vals_all, kind="stable")[:m]             # stable: deterministic on ties
    n = csr.shape[0]
    vecs = np.zeros((n, len(order)), dtype=np.float64)
    for col, pick in enumerate(order):
        _, rows, lv = cand[pick]
        vecs[rows, col] = lv                                   # a block eigenvector is 0 elsewhere
    vals = vals_all[order]
    vals = np.where(np.abs(vals) < 1e-12, 0.0, vals)
    return canonicalize(vals, vecs)


def smallest_eigpairs(l_sym: sp.spmatrix, m: int, dense_crossover: int = DENSE_CROSSOVER,
                      tol: float = 0.0, maxiter: int = 5000,
                      ncv: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return the m smallest (eigenvalues, eigenvectors) of symmetric PSD L_sym,
    ascending, canonicalized. Eigenvectors are columns of the returned (n, m) array.

    `ncv` is ARPACK's Krylov basis size (None: scipy's default, max(2m+1, 20)); it is clamped to
    [2m+1, n]. A wider basis restarts less on a clustered bottom spectrum, which is what a semantic
    continuum gives. The dense paths ignore it."""
    n = l_sym.shape[0]
    m = max(1, min(m, n))
    if n > dense_crossover and m < n:
        labels = _components(l_sym)
        if labels is not None:
            return _eigpairs_by_component(l_sym, m, labels, dense_crossover, tol, maxiter, ncv)
    arpack = {"tol": tol, "maxiter": maxiter}
    if ncv is not None:
        arpack["ncv"] = int(min(n, max(int(ncv), 2 * m + 1)))
    # A quarter of the spectrum or more is a dense problem whatever n is: ARPACK keeps
    # ncv ~ 2m+1 >= n/2 Lanczos vectors and reorthogonalizes them at O(n*ncv^2), which is already
    # eigh's O(n^3). The heat mixing probe's exact rung asks for m = membranes+1, so a mid-size
    # component can land here (measured n=600, m=400: dense 0.016s, ARPACK 0.128s); past m ~ 400
    # the probe counts eigenvalues instead (`HeatKernel.eigenvalue_at`, `eigcount`).
    if n <= dense_crossover or 4 * m >= n:
        w, v = _dense_eigpairs(l_sym, m)
    else:
        v0 = np.ones(n, dtype=np.float64)
        v0 /= np.linalg.norm(v0)
        lc = l_sym.tocsc()
        # SPECTRUM FLIP, tried before shift-invert. Lanczos converges fast to EXTREMAL eigenvalues
        # and poorly to interior ones, which is why plain which="SM" is unusable here. Reflecting
        # the spectrum -- B = ub*I - L, so L's smallest become B's largest -- puts the wanted end
        # where Lanczos is strongest, and needs only matrix-vector products. Shift-invert reaches
        # the same eigenpairs but FACTORIZES L to do it, and that factorization (SuperLU `gstrf`)
        # profiled at 18% of a whole fold.
        #
        # `ub` is a rigorous Gershgorin bound rather than the 2.0 a normalized Laplacian would
        # allow, so this stays correct for any symmetric PSD input this function is handed.
        # Eigenvalues come back as ub - mu; eigenvectors are unchanged by the reflection. Any
        # failure falls through to the factorizing paths below, which are unchanged.
        try:
            absl = abs(lc)
            # `np.asarray(...).ravel()` rather than `.A1`: a scipy sparse ARRAY (`csr_array`,
            # which scipy is migrating to) sums to a plain ndarray with no `.A1`, and the
            # AttributeError would be swallowed by the `except` below -- silently reverting
            # every fold to the factorizing path this block exists to avoid, with no signal.
            row_abs = np.asarray(absl.sum(axis=1)).ravel()
            ub = float((row_abs + lc.diagonal() - absl.diagonal()).max())
            if not np.isfinite(ub) or ub <= 0:
                raise ValueError("degenerate Gershgorin bound")
            flipped = (sp.eye(n, format="csc") * ub) - lc
            mu, v = spla.eigsh(flipped, k=m, which="LM", v0=v0, **arpack)
            w = ub - mu
            order = np.argsort(w)
            w, v = w[order], v[:, order]
            w = np.where(np.abs(w) < 1e-12, 0.0, w)
            return canonicalize(w, v)
        except Exception:
            pass
        # Shift-invert at sigma=0 targets the eigenvalues nearest 0 (the smallest). This factorizes
        # L, which is ALWAYS singular (0 is an eigenvalue); ARPACK normally perturbs, but a
        # rank-deficient graph (exact-duplicate rows / a disconnected component — which cleaner,
        # more repetitive signal makes common) can drive the LU factor to an EXACT zero pivot
        # ("Factor is exactly singular"). Fall back to a tiny negative shift so (L - sigma*I) =
        # L + |sigma|*I is SPD and the factorization is well-posed; the returned eigenpairs are
        # still those of L. Dense eigh is the backstop within its allocation budget.
        try:
            w, v = spla.eigsh(lc, k=m, sigma=0.0, which="LM", v0=v0, **arpack)
        except RuntimeError:
            try:
                w, v = spla.eigsh(lc, k=m, sigma=-1e-8, which="LM", v0=v0, **arpack)
            except RuntimeError:
                w, v = _dense_eigpairs(lc, m)
        order = np.argsort(w)
        w, v = w[order], v[:, order]
    # Clamp tiny negatives from round-off (L_sym is PSD).
    w = np.where(np.abs(w) < 1e-12, 0.0, w)
    return canonicalize(w, v)


def to_random_walk(vecs_sym: np.ndarray, d_inv_sqrt: np.ndarray) -> np.ndarray:
    """Convert L_sym eigenvectors phi to random-walk eigenvectors psi = D^{-1/2} phi
    (same eigenvalues). The lambda=0 vector becomes the constant vector. Re-canonicalize
    sign so the result is deterministic; columns are NOT re-orthonormalized (psi is
    orthonormal under the D-inner-product, which is what diffusion maps / PCCA+ expect)."""
    psi = (d_inv_sqrt[:, None] * vecs_sym)
    # sign-fix only (degeneracy already resolved in the symmetric basis)
    for c in range(psi.shape[1]):
        col = psi[:, c]
        k = int(np.argmax(np.abs(col)))
        if col[k] < 0:
            psi[:, c] = -col
    return psi
