"""The kNN bucket merge's shortcuts select exactly what the full merge selected.

* A wide heavy row is cut at the kk-th best of a strided sample of its columns, a LOWER bound on
  its own kk-th best, instead of partitioning every column: the sort keeps the same top kk.
* The mask is scanned flat rather than with a 2-D `nonzero`: same pairs, same order.
* `stage_batch` merges only the old rows an arrival can reach.

The bound is exact for any sample size, so these tests shrink `SAMPLE_COLUMNS` to make small
tiles take the sampled path, and compare against the merge as it stood before (kept verbatim).
"""
import zlib

import numpy as np
import pytest

from cognition.ng_engine._kernel import knn
from cognition.ng_engine._kernel.knn import KnnBuckets, _NO_KEY

from test_knn_novelty_reuse import source_graph, vectors


def _merge_reference(best_s, best_j, rows, t, cols, keys, kk, masked):
    """The full sort reference for `knn._merge`."""
    m, c = t.shape
    if m == 0 or c == 0:
        return
    tau = best_s[rows, kk - 1]
    mask = t >= tau[:, None]
    if masked:
        mask &= np.isfinite(t)
    counts = mask.sum(axis=1)
    heavy = np.flatnonzero(counts > 4 * kk)
    if heavy.size and c > kk:
        whole = heavy.size == m
        sub = t if whole else t[heavy]
        kth = np.partition(sub, c - kk, axis=1)[:, c - kk]
        if whole:
            mask &= t >= kth[:, None]
        else:
            mask[heavy] &= sub >= kth[:, None]
    hit = np.flatnonzero(mask.any(axis=1))
    if hit.size == 0:
        return
    r_loc, c_loc = np.nonzero(mask[hit])
    cand_r = hit[r_loc]
    cand_s = t[cand_r, c_loc]
    cand_j = cols[c_loc]
    old_rows = rows[hit]
    R = np.concatenate([np.repeat(hit, kk), cand_r])
    S = np.concatenate([best_s[old_rows].ravel(), cand_s])
    J = np.concatenate([best_j[old_rows].ravel(), cand_j])
    K = np.where(J >= 0, keys[np.maximum(J, 0)], _NO_KEY)
    order = np.lexsort((K, -S, R))
    R, S, J = R[order], S[order], J[order]
    starts = np.flatnonzero(np.r_[True, R[1:] != R[:-1]])
    rank = np.arange(R.size) - np.repeat(starts, np.diff(np.r_[starts, R.size]))
    keep = rank < kk
    dest = rows[R[keep]]
    best_s[dest, rank[keep]] = S[keep]
    best_j[dest, rank[keep]] = J[keep]


def _buckets(rng, n, kk, fill):
    """Buckets sorted best first: empty, partly filled, or full."""
    s = np.full((n, kk), -np.inf, dtype=np.float32)
    j = np.full((n, kk), -1, dtype=np.int64)
    for i in range(n):
        depth = {"empty": 0, "partial": int(rng.integers(0, kk)), "full": kk}[fill]
        if depth:
            vals = np.sort(rng.uniform(-0.2, 0.9, depth).astype(np.float32))[::-1]
            s[i, :depth] = vals
            j[i, :depth] = rng.choice(n, depth, replace=False)
    return s, j


@pytest.mark.parametrize("sample", [3, 8, 32])         # 3 < kk: the full partition, as before
@pytest.mark.parametrize("fill", ["empty", "partial", "full"])
@pytest.mark.parametrize("shape", [(1, 300), (24, 500), (300, 40)])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("transposed", [False, True])
def test_merge_selects_what_the_full_merge_selected(monkeypatch, sample, fill, shape, masked,
                                                    transposed):
    monkeypatch.setattr(knn, "SAMPLE_COLUMNS", sample)
    rng = np.random.default_rng(zlib.crc32(repr((sample, fill, shape, masked, transposed)).encode()))
    m, c = shape
    kk = 6
    n = m + c + 10
    # coarse values: many exact ties, which the key order must break the same way
    t = np.round(rng.uniform(-0.3, 1.0, (c, m) if transposed else (m, c)), 2).astype(np.float32)
    if transposed:
        t = t.T                                   # an F-ordered view, as `_merge(.., t.T, ..)`
    if masked:
        t = t.copy()
        t[rng.uniform(size=t.shape) < 0.3] = -np.inf
    rows = rng.choice(n, m, replace=False)
    cols = rng.choice(np.setdiff1d(np.arange(n), rows), c, replace=c > n - m)
    keys = rng.permutation(n).astype(np.int64)
    s0, j0 = _buckets(rng, n, kk, fill)
    s1, j1 = s0.copy(), j0.copy()
    _merge_reference(s0, j0, rows, t, cols, keys, kk, masked)
    knn._merge(s1, j1, rows, t, cols, keys, kk, masked)
    assert np.array_equal(s0, s1) and np.array_equal(j0, j1)


@pytest.mark.parametrize("sample", [10, 16])
def test_batched_buckets_still_equal_their_dense_oracle(monkeypatch, sample):
    """The `test_knn_novelty_reuse` oracle, with the sampled cut and the old-row filter engaged:
    every new row is wider than 2 * SAMPLE_COLUMNS against the rows before it."""
    monkeypatch.setattr(knn, "SAMPLE_COLUMNS", sample)
    x = vectors(220)
    width, base_size = 10, 100
    buckets = KnnBuckets(width)
    buckets.append(base_size)
    buckets.refresh(x[:base_size], 4)
    blocks = []
    for start, stop in [(100, 140), (140, 141), (141, 200), (200, 220)]:
        base = x[start:stop] @ x[:start].T
        within = x[start:stop] @ x[start:stop].T
        blocks.append((start, stop, base, within))
        buckets.append(stop - start)
        buckets.stage_batch(start, np.arange(start, stop), base, within)
    assert buckets.refresh(x, 4) == {"mode": "reused", "rows": 0}
    idx, sim = source_graph(x, width, blocks, base_size)
    assert np.array_equal(buckets.idx, idx)
    assert np.array_equal(buckets.sim, sim)
