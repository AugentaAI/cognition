"""Membrane topology — the spectral kernel that extracts NG membranes.

A membrane is a low-permeability metastable region of the diffusion graph. This
module is the computational core `membrane.py` builds on; the extraction is three steps:
(a) choose the number of membranes m from the graph spectrum (`auto_num_membranes`, a robust
self-tuning eigengap), (b) extract SOFT memberships chi_i(S) in [0,1] with PCCA+ (`pcca_plus`,
a deterministic inner-simplex vertex search on the dominant random-walk eigenvectors) and
optionally harden them (`hard_labels`, with an abstain floor), and (c) score a membrane's
trapping by permeability (`permeability`). Soft membership means a bridge experience is shared
across membranes rather than discarded as noise.

Contract
--------
Input : `vals`    — ascending Laplacian eigenvalues (the graph spectrum).
        `kmax`    — cap on the membrane count.
        `psi_rw`  — (n x m) dominant random-walk eigenvectors (from `spectral.to_random_walk`).
        `chi`     — (n x m) soft memberships (row-stochastic).
        `w`       — (n x n) sparse adjacency, with `labels` a hard membrane assignment and
                    `s` the membrane index; optional `measure` for mass-weighted volume.
Output: `auto_num_membranes(vals, kmax, gap_prominence=1.5)` -> int m >= 1.
        `pcca_plus(psi_rw, m)`            -> (n x m) row-stochastic soft memberships.
        `hard_labels(chi, chi_floor=0.0)` -> length-n int labels (argmax; -1 = abstain
                                             when chi_floor>0 and no membership clears it).
        `permeability(w, labels, s, measure=None)` -> float phi(S) (0.0 if a side has
                                             zero volume; lower = better-trapped membrane).
        `permeabilities(w, labels, parts, measure=None)` -> {s: permeability(w, labels, s)}
                                             for every s in `parts`, equal bit for bit, from
                                             one pass over `w`.
Pure  : deterministic given the inputs; no I/O or global state.
"""
from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np
import scipy.sparse as sp


def auto_num_membranes(vals: np.ndarray, kmax: int, gap_prominence: float = 1.5) -> int:
    """Deterministic self-tuning resolution: the number of membranes at the most *prominent*
    eigengap of L_sym's bottom spectrum.

        m* = argmax_{m in [2, kmax]} (lambda_m - lambda_{m-1}),
        accepted only if that gap is at least `gap_prominence` x the mean gap (else m = 1).

    This is the classic eigengap heuristic made robust and self-trusting:
      - The *trivial* gap lambda_0 -> lambda_1 (0 -> Fiedler) is excluded from the argmax, so a
        single well-connected blob does not masquerade as "the biggest gap." m = 1 is reached
        only through the prominence floor below -- i.e. when no gap stands out.
      - Scale is handled by the prominence ratio (best gap vs the average gap), not an absolute
        threshold, so the same rule works across corpora and embedding scales. Unlike a raw
        relative gap (gap / lambda_m), it does NOT bias toward coarse m -- it recovers a planted
        3-block as 3, not 2.
      - A disconnected graph with c components has c near-zero eigenvalues; the jump out of that
        zero block is the largest gap, so m = c (the components are honoured as membranes).
    Fully deterministic: reads only the sorted spectrum; the smallest m wins ties (coarser).
    """
    vals = np.asarray(vals, dtype=np.float64)
    K = int(max(1, min(kmax, len(vals) - 1)))
    if K < 2:
        return 1
    gaps = np.diff(vals[: K + 1])          # gaps[m-1] = lambda_m - lambda_{m-1}, m = 1..K
    interior = gaps[1:]                     # drop the trivial m=1 gap (lambda_0 -> lambda_1)
    if interior.size == 0:
        return 1
    best = int(np.argmax(interior)) + 2     # +1 for the dropped gap, +1 to map gap-index -> m
    mean_gap = float(np.mean(gaps[gaps > 0])) if np.any(gaps > 0) else 0.0
    if mean_gap <= 0 or float(interior.max()) < gap_prominence * mean_gap:
        return 1                            # no gap stands out -> a single membrane
    return best


def _inner_simplex_vertices(x: np.ndarray, m: int) -> List[int]:
    """Deterministic vertex search (Deuflhard-Weber inner-simplex) selecting m rows of
    x that span the largest simplex. Used by PCCA+."""
    n = x.shape[0]
    m = min(m, n)
    ortho = x.astype(np.float64).copy()
    index = [int(np.argmax(np.linalg.norm(ortho, axis=1)))]
    # translate so the first chosen vertex is the origin
    ortho = ortho - x[index[0]]
    for _ in range(1, m):
        nrm = np.linalg.norm(ortho, axis=1)
        nxt = int(np.argmax(nrm))
        index.append(nxt)
        v = ortho[nxt].copy()
        nv = np.linalg.norm(v)
        if nv <= 1e-15:
            break
        v = v / nv
        ortho = ortho - np.outer(ortho @ v, v)  # Gram-Schmidt deflation
    # pad (degenerate) if needed
    while len(index) < m:
        index.append(index[-1])
    return index


def pcca_plus(psi_rw: np.ndarray, m: int) -> np.ndarray:
    """Soft membrane membership chi (n, m) via the linear (inner-simplex) PCCA+ map.

    Input: the m dominant random-walk eigenvectors (column 0 ~ constant). Output rows
    sum to 1; negatives from the linear map are clamped and renormalized (the standard
    feasibilization step). This is PCCA+ without the optional crispness optimization."""
    n = psi_rw.shape[0]
    m = int(max(1, min(m, psi_rw.shape[1], n)))
    if m == 1:
        return np.ones((n, 1), dtype=np.float64)
    x = psi_rw[:, :m]
    idx = _inner_simplex_vertices(x, m)
    xc = x[idx, :]
    try:
        a = np.linalg.inv(xc)
    except np.linalg.LinAlgError:
        a = np.linalg.pinv(xc)
    chi = x @ a
    chi = np.clip(chi, 0.0, None)
    rs = chi.sum(axis=1, keepdims=True)
    rs[rs == 0.0] = 1.0
    return chi / rs


def hard_labels(chi: np.ndarray, chi_floor: float = 0.0) -> np.ndarray:
    """Argmax membership per node (deterministic: first max on ties).

    chi_floor > 0 gives membranes an *abstain* option: a node whose top membership
    max_s chi_i(S) is below the floor belongs to no membrane strongly enough, so it is
    held out as an outlier (label -1) instead of being forced into the nearest membrane.
    This recovers v1's ability to say "belongs nowhere" without v1's hard partition."""
    lab = np.argmax(chi, axis=1)
    if chi_floor > 0.0:
        lab = np.where(chi.max(axis=1) < chi_floor, -1, lab)
    return lab


def permeability(w: sp.spmatrix, labels: np.ndarray, s: int, measure: np.ndarray = None) -> float:
    """phi(S) = w(dS) / min(vol(S), vol(V\\S)) for the node set S = {labels==s}.

    w(dS) is the cut weight: the total weight of the cut-set dS, the bonds with one end in S and
    the other in V\\S. The cut is the partition (S, V\\S) itself.

    Volume defaults to the weighted degree d_i. When a `measure` (mu_i = d_i * salience m_i)
    is supplied, volume is mass-weighted: a salient region carries more volume, so the same
    cut weight yields LOWER permeability -- a recalled membrane deepens (salience expressed as
    mass)."""
    w = w.tocsr()
    d = np.asarray(measure).ravel() if measure is not None else np.asarray(w.sum(axis=1)).ravel()
    in_s = labels == s
    vol_s = float(d[in_s].sum())
    vol_c = float(d[~in_s].sum())
    if min(vol_s, vol_c) <= 0:
        return 0.0
    # cut weight w(dS) = total weight of the cut-set, the bonds crossing the boundary
    coo = w.tocoo()
    cross = (in_s[coo.row] != in_s[coo.col])
    cut_weight = float(coo.data[cross].sum()) / 2.0  # each undirected edge counted twice
    return cut_weight / min(vol_s, vol_c)


#: `permeabilities` skips a part's complement volume when the part holds at most this share of the
#: whole: with nonnegative finite degrees, floating summation cannot then make vol(V\S) fall below
#: vol(S) -- its error is a few units in the last place, the margin is 10% of the total -- so
#: min(vol(S), vol(V\S)) is vol(S) exactly and the complement's own bits are never read.
_COMPLEMENT_SKIP_SHARE = 0.45


def permeabilities(w: sp.spmatrix, labels: np.ndarray, parts: Iterable[int],
                   measure: np.ndarray = None) -> Dict[int, float]:
    """`{s: permeability(w, labels, s, measure) for s in parts}`, equal BIT FOR BIT, in one pass.

    `permeability` rescans the whole matrix for every part -- degrees, a COO copy and a crossing
    mask over every stored entry -- so scoring all of a fold's parts cost O(parts x nnz): 2.3 s over
    4,433 calls of a 20k-claim capped genesis. This computes the degrees and the COO form
    once and then, for each part, hands numpy exactly the arrays the per-part call would build:

      * the cut: every stored entry with one endpoint labelled s and the other not, in ascending
        COO position -- the order the boolean mask selects them in -- so `data[...].sum()` sees the
        same values in the same order and returns the same float;
      * vol(S): the part's degrees in ascending node order, as `d[labels == s]` yields them;
      * vol(V\\S): read only when the skip above does not apply, as `d[labels != s]`.

    Nothing here sums with `bincount`, `add.at` or `total - vol(S)`, any of which would round
    differently, and `w` is never modified (no `sum_duplicates`/`eliminate_zeros`/sorting)."""
    w = w.tocsr()
    labels = np.asarray(labels)
    d = np.asarray(measure).ravel() if measure is not None else np.asarray(w.sum(axis=1)).ravel()
    coo = w.tocoo()
    lr, lc = labels[coo.row], labels[coo.col]
    crossing = np.flatnonzero(lr != lc)                    # ascending COO positions
    # Each crossing entry is in the cut of BOTH endpoint labels; group by label, positions ascending.
    lab2 = np.concatenate([lr[crossing], lc[crossing]])
    pos2 = np.concatenate([crossing, crossing])
    order = np.lexsort((pos2, lab2))
    lab2, pos2 = lab2[order], pos2[order]
    node_order = np.argsort(labels, kind="stable")         # ascending nodes within each label
    node_labels = labels[node_order]
    total = float(d.sum())
    can_skip = bool(np.isfinite(total) and np.all(d >= 0))
    out: Dict[int, float] = {}
    for s in parts:
        s = int(s)
        a, b = np.searchsorted(node_labels, [s, s + 1])  # integer labels: [s, s+1) is label s
        vol_s = float(d[node_order[a:b]].sum())
        if vol_s <= 0:
            out[s] = 0.0                                  # min(vol_s, vol_c) <= 0, as permeability
            continue
        if can_skip and vol_s <= _COMPLEMENT_SKIP_SHARE * total:
            vol_min = vol_s
        else:
            vol_c = float(d[labels != s].sum())
            if min(vol_s, vol_c) <= 0:
                out[s] = 0.0
                continue
            vol_min = min(vol_s, vol_c)
        c, e = np.searchsorted(lab2, [s, s + 1])
        cut_weight = float(coo.data[pos2[c:e]].sum()) / 2.0
        out[s] = cut_weight / vol_min
    return out
