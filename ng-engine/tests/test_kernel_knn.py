"""`_kernel/knn.topk_symmetric` -- the fold's exact kNN.

Two kinds of input. INTEGER vectors (entries in {-2..2}) make every inner product an exact small
integer in float32 whatever order a BLAS kernel sums in, so on them the result can be compared
bit for bit -- against a brute-force oracle, across block sizes -- and ties (which integer data
has in abundance) must be broken by the key alone. REAL vectors check the regime the fold runs
in, where float32 rounding can only matter at near-ties.
"""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from cognition.ng_engine._kernel.knn import topk_symmetric
from ng_engine_corpus import clustered_unit_vectors


def _integer_vectors(n, d=12, seed=0):
    return np.random.default_rng(seed).integers(-2, 3, size=(n, d)).astype(np.float32)


def _oracle(x, k, keys=None):
    """Brute force: the full Gram matrix in float64, then a stable sort by (-sim, key)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    kk = min(k, n - 1)
    keys = np.arange(n) if keys is None else np.asarray(keys)
    g = x @ x.T
    idx = np.empty((n, kk), dtype=np.int64)
    sim = np.empty((n, kk))
    for i in range(n):
        others = np.array([j for j in range(n) if j != i], dtype=np.int64)
        order = np.lexsort((keys[others], -g[i, others]))[:kk]
        idx[i], sim[i] = others[order], g[i, others[order]]
    return idx, sim


@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("n", [1, 2, 5, 6, 63, 64, 65, 199])
def test_exact_on_integer_data_against_the_oracle(n, k):
    """Bit-exact, ties included, at every size around a 64-wide block boundary."""
    x = _integer_vectors(n, seed=n * 10 + k)
    idx, sim = topk_symmetric(x, k, block=64)
    assert idx.shape == sim.shape == (n, min(k, max(n - 1, 0)))
    if n <= 1:
        return
    want_idx, want_sim = _oracle(x, k)
    assert np.array_equal(idx, want_idx)
    assert np.array_equal(sim.astype(np.float64), want_sim)


def test_ties_are_broken_by_order_key_not_by_position():
    x = np.ones((10, 4), dtype=np.float32)            # every pair ties
    keys = np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
    idx, _ = topk_symmetric(x, 3, block=4, order_key=keys)
    want, _ = _oracle(x, 3, keys)
    assert np.array_equal(idx, want)
    assert list(idx[9]) == [8, 7, 6]                  # lowest keys win among the others


def test_self_is_never_a_neighbour_but_a_duplicate_is():
    """The old builder skipped column 0 as 'self', which drops a duplicate that sorts first."""
    x = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    idx, sim = topk_symmetric(x, 1)
    assert list(idx[:, 0]) == [1, 0, 0]
    assert np.all(idx != np.arange(3)[:, None])
    assert list(sim[:, 0]) == [1.0, 1.0, 0.0]


def test_fewer_nodes_than_k_returns_every_other_node():
    x = _integer_vectors(4, seed=3)
    idx, _ = topk_symmetric(x, 10)
    assert idx.shape == (4, 3)
    for i in range(4):
        assert set(idx[i]) == set(range(4)) - {i}


@pytest.mark.parametrize("block", [1, 7, 64, 257, 4096])
def test_block_size_never_changes_the_answer_on_exact_data(block):
    x = _integer_vectors(300, seed=5)
    ref = topk_symmetric(x, 5, block=64)
    got = topk_symmetric(x, 5, block=block)
    assert np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])


def test_repeated_runs_are_bit_identical():
    x = clustered_unit_vectors(700, dim=64, seed=2)
    a, b = topk_symmetric(x, 5, block=128), topk_symmetric(x, 5, block=128)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_real_vectors_match_the_oracle_except_near_ties():
    x = clustered_unit_vectors(900, dim=64, seed=4)
    idx, sim = topk_symmetric(x, 5, block=128)
    want_idx, want_sim = _oracle(x, 6)
    gap = want_sim[:, 4] - want_sim[:, 5]              # 5th vs 6th neighbour, float64
    for i in range(len(x)):
        if gap[i] >= 1e-6:
            assert set(idx[i]) == set(want_idx[i, :5])
    assert np.abs(sim.astype(np.float64) - want_sim[:, :5]).max() <= 1e-6


def test_rows_are_ordered_best_first():
    x = clustered_unit_vectors(500, dim=32, seed=6)
    _, sim = topk_symmetric(x, 5, block=100)
    assert np.all(np.diff(sim, axis=1) <= 0)


def test_memory_is_bounded_by_the_tile_not_the_gram_matrix():
    """n=8192 x d=1024: the Gram matrix is 256 MB in float32 and sklearn's slab path peaked at
    2.4 GB; this holds one 1024-wide tile, its masks and a partition."""
    x = np.random.default_rng(0).standard_normal((8192, 1024)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    tracemalloc.start()
    topk_symmetric(x, 5)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak <= 64 * 2 ** 20, f"peak {peak / 2 ** 20:.0f} MB"


def test_rejects_malformed_input():
    with pytest.raises(ValueError):
        topk_symmetric(np.ones(3), 2)
    with pytest.raises(ValueError):
        topk_symmetric(np.ones((3, 2)), 0)
    with pytest.raises(ValueError):
        topk_symmetric(np.ones((3, 2)), 2, order_key=[1, 2])
