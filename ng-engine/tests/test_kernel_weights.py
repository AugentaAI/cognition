"""`_kernel/weights.build_weights` on the symmetric bucket kNN.

The graph it returns must keep the old builder's contract -- symmetric, nonnegative, zero
diagonal, union-with-max of each row's k best -- and agree with the frozen reference builder
(tests/ng_engine_reference_knn.py) except where float32 rounding meets a near-tie, for both the
shipped cosine kernel and the gaussian ablation kernel.
"""
from __future__ import annotations

import time

import numpy as np
import pytest
import scipy.sparse as sp
from threadpoolctl import threadpool_limits   # scikit-learn's own dependency; the oracle needs it

from cognition.ng_engine._kernel import weights
from ng_engine_corpus import clustered_unit_vectors
from ng_engine_reference_knn import reference_build_weights

K = 5


def _tie_rows(x, k):
    g = x @ x.T
    np.fill_diagonal(g, -np.inf)
    top = np.sort(np.partition(g, -(k + 1), axis=1)[:, -(k + 1):], axis=1)
    return set(np.flatnonzero(top[:, 1] - top[:, 0] < 1e-5))


@pytest.mark.parametrize("kernel", ["cosine", "gaussian"])
def test_graph_contract(kernel):
    x = clustered_unit_vectors(800, dim=48, seed=1)
    w = weights.build_weights(x, k=K, kernel=kernel, sigma_scale=2)
    assert sp.issparse(w) and w.shape == (800, 800) and w.dtype == np.float64
    assert abs(w - w.T).max() == 0.0
    assert w.diagonal().max() == 0.0 and w.min() >= 0.0
    assert w.nnz <= 2 * K * 800
    assert np.all(np.diff(w.indptr) >= 1)            # every node has at least its own k


@pytest.mark.parametrize("kernel,sigma_scale", [("cosine", 2), ("gaussian", 2), ("gaussian", 7)])
def test_matches_the_reference_builder_except_near_ties(kernel, sigma_scale):
    x = clustered_unit_vectors(1500, dim=96, seed=9)
    k = max(K, sigma_scale)
    new = weights.build_weights(x, k=k, kernel=kernel, sigma_scale=sigma_scale).tocsr()
    ref = reference_build_weights(x, k=k, kernel=kernel, sigma_scale=sigma_scale).tocsr()
    ties = _tie_rows(x, k)
    for i in range(new.shape[0]):
        a = set(new.indices[new.indptr[i]:new.indptr[i + 1]])
        b = set(ref.indices[ref.indptr[i]:ref.indptr[i + 1]])
        if a != b:                                    # only a tie row or a tie row's partner
            assert i in ties or any(j in ties for j in a ^ b), f"row {i} differs off a tie"
    both = (new != 0).multiply(ref != 0)
    assert abs(new.multiply(both) - ref.multiply(both)).max() <= 1e-5


def test_srit_factor_scales_weights_by_endpoint_novelty():
    x = clustered_unit_vectors(200, dim=16, seed=3)
    s = np.linspace(0.2, 1.0, 200)
    plain = weights.build_weights(x, k=K, kernel="cosine")
    gated = weights.build_weights(x, k=K, kernel="cosine", srit_gamma=1.0, srit_novelty=s)
    ref = reference_build_weights(x, k=K, kernel="cosine", srit_gamma=1.0, srit_novelty=s)
    assert (gated != 0).sum() == (plain != 0).sum()
    assert abs(gated - ref).max() <= 1e-5


def test_duplicates_keep_all_k_neighbours():
    """The old builder skipped kNN column 0 as 'self'. With an exact duplicate that column can
    be the duplicate, and self then lands in column 1 and is skipped too: one neighbour lost.
    Excluding self by index keeps k."""
    x = np.array([[1, 0, 0], [1, 0, 0], [0.8, 0.6, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    w = weights.build_weights(x, k=2, kernel="cosine").tocsr()
    for i in range(len(x)):
        assert i not in set(w.indices[w.indptr[i]:w.indptr[i + 1]])
    assert w[0, 1] == pytest.approx(1.0) and w[1, 0] == pytest.approx(1.0)


def test_unknown_kernel_is_refused():
    with pytest.raises(ValueError):
        weights.build_weights(clustered_unit_vectors(10, dim=8), k=3, kernel="laplacian")


def test_empty_and_singleton_inputs():
    assert weights.build_weights(np.zeros((0, 4)), k=3, kernel="cosine").shape == (0, 0)
    assert weights.build_weights(np.ones((1, 4)), k=3, kernel="cosine").nnz == 0


def test_faster_than_the_reference_builder():
    """Compare symmetric tiles against scikit-learn on one BLAS thread (best of three).

    Symmetric tiles save half the multiply-adds. A large thread pool can mask that
    difference by parallelizing the reference product. Use CPU time so preemption
    does not count against either implementation."""
    x = clustered_unit_vectors(6000, dim=256, seed=12)

    def best(fn):
        times = []
        for _ in range(3):
            t = time.process_time()
            fn(x, k=K, kernel="cosine")
            times.append(time.process_time() - t)
        return min(times)

    with threadpool_limits(limits=1):
        assert best(weights.build_weights) < best(reference_build_weights)
