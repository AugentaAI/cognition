"""The Subspace--Residual Informativeness Test (SRIT).

A candidate embedding is *informative* relative to a cluster when its
displacement from the cluster center points in a direction the cluster's members
have not used, and *redundant* when it merely reuses existing directions. SRIT
turns that into a hypothesis test: it scores the candidate by the fraction of its
displacement energy that falls **orthogonal** to the subspace the members span
(the residual fraction ``1 - kappa``), then calibrates that residual against the
members' own leave-one-out residuals to get a conformal ``p``-value. The verdict
is *informative* iff ``p <= alpha`` AND ``1 - kappa >= tau``.

It is purely linear-algebraic — one SVD plus matrix-vector products, no model
call — and deterministic given the inputs, which is what lets the pipeline use it
as a cheap, reproducible redundancy gate.

In this pipeline the candidate is a newly proposed engram's *medoid* summary
vector and the cluster is the *nearest other* engram's observation members.
Scoring an engram's medoid against its own cluster would be degenerate — the
medoid is by construction central, so it always reads redundant — hence the test
is only meaningful *between* engrams.

Contract
--------
Input : `srit_test(x, members, *, alpha=0.1, tau=0.2, theta=0.1, background=None,
        standardize=False)` — `x` an L2-normalized candidate vector; `members` a
        (k x d) array of >= 2 L2-normalized member vectors; `background` an optional
        pooled null of residuals to calibrate against (else the members' own
        leave-one-out residuals are used); `standardize` Beta-CDF-transforms residuals.
Output: `SritResult(residual, p_value, informative, rank, k)` — `residual` = 1 - kappa,
        `p_value` conformal (floor 1/(k+1)), `informative` = (p <= alpha and residual >= tau).
        Lower-level building blocks: `subspace(members, theta)` -> (centroid, orthonormal
        basis Q); `residual_fraction(x, c, q)` -> float in [0, 1].
Raises: ValueError if fewer than two member vectors are supplied.
Pure  : one SVD + matrix-vector products; deterministic, no model call, no I/O.

Reference: K. Bedoya, "The Subspace--Residual Informativeness Test (SRIT)".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class SritResult:
    """Outcome of one SRIT test.

    `residual` is ``1 - kappa`` (fraction of the candidate's displacement that is
    orthogonal to the cluster subspace — larger means more novel). `p_value` is
    the conformal probability that a genuine member would show a residual at least
    this large; its floor is ``1 / (k + 1)``. `informative` is the two-part
    decision ``p <= alpha and residual >= tau``. `rank` is the subspace dimension
    chosen by `theta`, `k` the number of calibration members.
    """

    residual: float
    p_value: float
    informative: bool
    rank: int
    k: int


def subspace(members: np.ndarray, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Centroid and orthonormal subspace basis for a set of member vectors.

    Returns ``(c, Q)`` where ``c`` is the centroid and ``Q`` (d x r) holds the
    leading right singular vectors of the centered members, keeping every singular
    value above ``theta * sigma_1``. ``r`` is at most ``min(k - 1, d)``; with a
    single distinct direction (or all members coincident) ``Q`` can be empty.
    """
    members = np.asarray(members, dtype=np.float64)
    c = members.mean(axis=0)
    centered = members - c
    # full_matrices=False keeps Vt at (min(k,d), d); rows are the right singular
    # vectors. economy SVD is enough since we only need the leading r of them.
    _, sigma, vt = np.linalg.svd(centered, full_matrices=False)
    if sigma.size == 0 or sigma[0] <= 0.0:
        r = 0
    else:
        r = int(np.count_nonzero(sigma > theta * sigma[0]))
    q = vt[:r].T  # (d, r)
    return c, q


def residual_fraction(x: np.ndarray, c: np.ndarray, q: np.ndarray) -> float:
    """Fraction ``1 - kappa`` of ``x - c`` orthogonal to ``col(q)``.

    ``kappa = ||Q^T v||^2 / ||v||^2`` is the captured (in-subspace) fraction, so
    the residual is its complement. A zero-length displacement is treated as fully
    captured (residual 0): a near-duplicate carries no new direction. An empty
    basis means the cluster spans nothing, so all of ``v`` is residual.
    """
    v = np.asarray(x, dtype=np.float64) - c
    nv2 = float(v @ v)
    if nv2 == 0.0:
        return 0.0
    if q.shape[1] == 0:
        return 1.0
    proj = q.T @ v
    kappa = float(proj @ proj) / nv2
    # Clamp away tiny negative/over-one drift from floating point.
    return float(min(1.0, max(0.0, 1.0 - kappa)))


def _loo_null(members: np.ndarray, theta: float) -> np.ndarray:
    """Leave-one-out residual fractions: each member scored against the rest.

    This is the empirical null — the residuals genuine members produce — that the
    candidate's residual is ranked against. Members hug their own subspace far
    more tightly than a random direction would, which is exactly why this null
    (not the isotropic Beta reference) answers the decision-relevant question
    "is the candidate as aligned as a true member?".
    """
    members = np.asarray(members, dtype=np.float64)
    k = members.shape[0]
    scores = np.empty(k, dtype=np.float64)
    for j in range(k):
        others = np.delete(members, j, axis=0)
        c_j, q_j = subspace(others, theta)
        scores[j] = residual_fraction(members[j], c_j, q_j)
    return scores


def _std_novelty(s: float, r: int, d: int) -> float:
    """Standardize a residual to a rank-comparable novelty via the isotropic Beta.

    Under a structureless (rotationally uniform) offset, ``kappa ~ Beta(r/2,
    (d-r)/2)``, so residuals from clusters of different rank ``r`` are not directly
    comparable. ``q = P(kappa <= 1 - s)`` is the isotropic probability of being at
    least as novel as ``s``; ``1 - q`` rises with novelty and lives on a common
    [0, 1] scale regardless of ``r``, which is what makes leave-one-out residuals
    poolable across clusters. betainc is imported lazily so the unpooled path stays numpy-only.
    """
    if r <= 0:
        return 1.0      # empty subspace: all displacement orthogonal -> max novel
    if r >= d:
        return 0.0      # subspace fills the space: no orthogonal room
    from scipy.special import betainc

    kappa = min(1.0, max(0.0, 1.0 - s))
    q = float(betainc(r / 2.0, (d - r) / 2.0, kappa))
    return 1.0 - q


def srit_test(
    x: np.ndarray,
    members: np.ndarray,
    *,
    alpha: float = 0.1,
    tau: float = 0.2,
    theta: float = 0.1,
    background: Optional[np.ndarray] = None,
    standardize: bool = False,
) -> SritResult:
    """Run SRIT for candidate ``x`` against cluster ``members``.

    ``members`` must hold at least two L2-normalized member vectors (so a subspace
    can be formed); ``x`` is the L2-normalized candidate. Caller is responsible for
    normalization — geometry is carried on the unit sphere. Raises ``ValueError``
    if fewer than two members are supplied.

    The reported ``residual`` (and the ``tau`` effect-size check) is always the raw
    fraction ``1 - kappa``. The ``p_value`` is calibrated against ``background``
    when one is supplied (a pooled null across clusters) — using the matching
    ``standardize`` scale — otherwise against this cluster's own leave-one-out
    members. ``k`` reports the effective null size (pooled size, or the member
    count).
    """
    members = np.asarray(members, dtype=np.float64)
    if members.ndim != 2 or members.shape[0] < 2:
        raise ValueError("SRIT needs at least two member vectors")

    c, q = subspace(members, theta)
    s = residual_fraction(x, c, q)
    r, d = q.shape[1], members.shape[1]

    if background is not None and len(background) > 0:
        # Compare on the same scale the background was built on; larger = more novel.
        novelty = _std_novelty(s, r, d) if standardize else s
        n = int(len(background))
        p = (1 + int(np.count_nonzero(np.asarray(background) >= novelty))) / (n + 1)
        k = n
    else:
        null = _loo_null(members, theta)
        k = int(null.shape[0])
        # Conformal p-value: 1 plus the count of members at least as novel, over k+1.
        p = (1 + int(np.count_nonzero(null >= s))) / (k + 1)

    informative = (p <= alpha) and (s >= tau)
    return SritResult(residual=s, p_value=p, informative=informative, rank=r, k=k)
