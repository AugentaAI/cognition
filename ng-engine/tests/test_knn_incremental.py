"""`_kernel/knn.KnnBuckets` -- the k-NN kept between consolidations.

The claim under test: after any sequence of appends and removals, `refresh` leaves every row's k
best neighbours equal to a from-scratch `topk_symmetric` over the current rows, while computing
only the rows that changed. On INTEGER vectors every inner product is exact in float32, so that
equality is checked bit for bit, ties (broken by row position) included.
"""
from __future__ import annotations

import numpy as np
import pytest

from cognition.ng_engine._kernel.knn import KnnBuckets, topk_symmetric
from ng_engine_corpus import clustered_unit_vectors

K, SLACK = 5, 5


def _integer_rows(n, seed, d=10):
    return np.random.default_rng(seed).integers(-2, 3, size=(n, d)).astype(np.float32)


def _assert_exact(b: KnnBuckets, x, k=K):
    idx, sim = b.neighbours(k)
    ref_idx, ref_sim = topk_symmetric(x, k)
    assert np.array_equal(idx, ref_idx)
    assert np.array_equal(sim, ref_sim)


@pytest.mark.parametrize("seed", range(8))
def test_random_insert_and_delete_sequences_stay_exact(seed):
    rng = np.random.default_rng(seed)
    x = _integer_rows(200, seed)
    b = KnnBuckets(K + SLACK)
    b.append(len(x))
    assert b.refresh(x, K)["mode"] == "full"
    _assert_exact(b, x)
    modes = []
    for step in range(12):
        if step % 3 != 2:                                    # remove a few rows (forgetting)
            drop = rng.choice(len(x), size=rng.integers(1, 6), replace=False)
            keep = np.setdiff1d(np.arange(len(x)), drop)
            x = x[keep]
            b.compact(keep)
        add = _integer_rows(int(rng.integers(1, 25)), seed * 100 + step)
        x = np.vstack([x, add])
        b.append(len(add))
        out = b.refresh(x, K)
        modes.append(out["mode"])
        _assert_exact(b, x)
    assert "incremental" in modes


def test_real_vectors_stay_within_the_near_tie_envelope():
    x = clustered_unit_vectors(1200, dim=64, seed=3).astype(np.float32)
    b = KnnBuckets(K + SLACK)
    b.append(1000)
    b.refresh(x[:1000], K)
    b.append(200)
    assert b.refresh(x, K) == {"mode": "incremental", "rows": 200}
    idx, sim = b.neighbours(K)
    ref_idx, ref_sim = topk_symmetric(x, K)
    assert np.abs(sim.astype(np.float64) - ref_sim).max() <= 1e-6
    g = x.astype(np.float64) @ x.astype(np.float64).T
    np.fill_diagonal(g, -np.inf)
    top = np.sort(np.partition(g, -(K + 1), axis=1)[:, -(K + 1):], axis=1)
    clear = top[:, 1] - top[:, 0] >= 1e-6
    for i in np.flatnonzero(clear):
        assert set(idx[i]) == set(ref_idx[i])


def test_only_new_rows_are_computed():
    x = _integer_rows(300, 1)
    b = KnnBuckets(K + SLACK)
    b.append(280)
    b.refresh(x[:280], K)
    b.append(20)
    assert b.refresh(x, K) == {"mode": "incremental", "rows": 20}


def test_a_row_that_loses_its_exact_k_is_recomputed():
    """Remove more of one row's bucket than the slack can absorb: that row, and only rows like
    it, are recomputed against everything."""
    x = _integer_rows(120, 2)
    b = KnnBuckets(K + SLACK)
    b.append(120)
    b.refresh(x, K)
    victim = 7
    gone = b.idx[victim, :SLACK + 1]                         # 6 of its 10: depth 10 -> 4 < k
    keep = np.setdiff1d(np.arange(120), gone)
    b.compact(keep)
    new_victim = int(np.flatnonzero(keep == victim)[0])
    assert b.depth[new_victim] == K + SLACK - (SLACK + 1)
    stale_before = int(np.sum(b.depth < K))
    out = b.refresh(x[keep], K)
    assert out == {"mode": "incremental", "rows": stale_before}
    _assert_exact(b, x[keep])


def test_heavy_churn_falls_back_to_a_full_build():
    x = _integer_rows(100, 3)
    b = KnnBuckets(K + SLACK)
    b.append(60)
    b.refresh(x[:60], K)
    b.append(40)                                             # 40 new of 100: 2*40 < 100
    assert b.refresh(x, K)["mode"] == "incremental"
    b.append(100)                                            # 100 new of 200: half -> full
    y = np.vstack([x, _integer_rows(100, 4)])
    assert b.refresh(y, K) == {"mode": "full", "rows": 200}
    _assert_exact(b, y)


def test_small_graphs_and_the_switch_off_always_rebuild():
    x = _integer_rows(40, 5)
    b = KnnBuckets(K + SLACK)
    b.append(8)
    assert b.refresh(x[:8], K)["mode"] == "full"             # n <= width + 1
    b.append(32)
    assert b.refresh(x, K, incremental=False) == {"mode": "full", "rows": 40}
    _assert_exact(b, x)


def test_compaction_counts_only_removals_inside_the_exact_prefix():
    b = KnnBuckets(4)
    b._reset(6)
    b.idx[0] = [1, 2, 3, 4]
    b.sim[0] = [0.9, 0.8, 0.7, 0.6]
    b.depth[0] = 2                                           # only [1, 2] are guaranteed
    b.compact([0, 1, 2, 3, 5])                               # removes row 4 (outside the prefix)
    assert b.depth[0] == 2 and list(b.idx[0]) == [1, 2, 3, -1]
    b.compact([0, 2, 3, 4])                                  # removes row 1 (inside the prefix)
    assert b.depth[0] == 1 and list(b.idx[0]) == [1, 2, -1, -1]   # renumbered: 2->1, 3->2
    assert list(b.sim[0][:2]) == pytest.approx([0.8, 0.7])


def test_round_trip_is_bit_exact_and_misalignment_is_refused():
    x = clustered_unit_vectors(150, dim=16, seed=7).astype(np.float32)
    b = KnnBuckets(K + SLACK)
    b.append(150)
    b.refresh(x, K)
    b.append(3)                                              # pending rows serialize as empty
    again = KnnBuckets.from_dict(b.to_dict(), 153)
    assert np.array_equal(again.idx, b.idx) and np.array_equal(again.sim, b.sim)
    assert np.array_equal(again.depth, b.depth)
    with pytest.raises(ValueError):
        KnnBuckets.from_dict(b.to_dict(), 152)


def test_neighbours_refuse_stale_buckets_and_refresh_resets_a_misaligned_matrix():
    x = _integer_rows(50, 8)
    b = KnnBuckets(K + SLACK)
    b.append(50)
    with pytest.raises(RuntimeError):
        b.neighbours(K)
    b.refresh(x, K)
    assert b.refresh(x[:45], K)["mode"] == "full"            # 45 rows against 50 buckets
    _assert_exact(b, x[:45])
