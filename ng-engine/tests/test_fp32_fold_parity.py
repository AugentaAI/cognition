"""Compare float32 and float64 folds on the same synthetic data.

The reference fold uses float64 and a frozen kNN builder. The corpus is anisotropic
and clustered, with exactly representable float32 values and three consolidations.
The partition comparison allows for ties.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from cognition.ng_engine import contract, novelty, pipeline
from cognition.ng_engine.contract import ExpNode
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import T0
from ng_engine_corpus import clustered_unit_vectors
from ng_engine_reference_knn import ReferenceBuckets, reference_build_weights

N, DIM = 1500, 128
T_NOW = T0 + timedelta(days=21)


def _corpus():
    x = clustered_unit_vectors(N, dim=DIM, seed=23)
    step = (T_NOW - T0) / (N + 1)
    return [ExpNode(node_id=f"n{i:05d}", text=f"claim {i}", timestamp=T0 + step * (i + 1),
                    embedding=x[i]) for i in range(N)]


def _fold(fold_mode):
    cfg = NGConfig(membrane_fold=fold_mode, preserve_distinct_observations=True)
    state = replay(_corpus(), [], T_NOW, cfg)
    return (list(state.ids), state.labels_array().copy(), len(state.mset.membranes),
            type(state.knn).__name__)


@pytest.fixture
def float64_engine(monkeypatch):
    for module in (contract, pipeline, novelty):
        monkeypatch.setattr(module, "EMBEDDING_DTYPE", np.float64)
    # The fold keeps its kNN in `KnnBuckets`; the oracle recomputes the old float64 sklearn search
    # at every consolidation instead.
    monkeypatch.setattr(pipeline, "KnnBuckets", ReferenceBuckets)
    monkeypatch.setattr(pipeline._v2weights, "build_weights", reference_build_weights)
    # Extend only the oracle's adapter interface. Its frozen float64 search
    # ignores arrival products and still recomputes everything at refresh.
    reference_refresh = ReferenceBuckets.refresh

    def refresh(self, x, k, *, incremental=True, block=1024, preserve_sources=False):
        return reference_refresh(self, x, k, incremental=incremental, block=block)

    monkeypatch.setattr(ReferenceBuckets, "refresh", refresh)
    monkeypatch.setattr(ReferenceBuckets, "stage_batch", lambda self, *args: None,
                        raising=False)


def _moved_fraction(a, b):
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    cm = np.zeros((ua.size, ub.size), dtype=np.int64)
    np.add.at(cm, (ia, ib), 1)
    r, c = linear_sum_assignment(-cm)
    return 1.0 - cm[r, c].sum() / a.size


@pytest.mark.parametrize("fold_mode", ["flat", "recursive"])
def test_float32_fold_matches_the_float64_engine(request, fold_mode):
    ids32, labels32, count32, knn32 = _fold(fold_mode)
    request.getfixturevalue("float64_engine")
    ids64, labels64, count64, knn64 = _fold(fold_mode)

    assert (knn32, knn64) == ("KnnBuckets", "ReferenceBuckets")   # the oracle really swapped in
    assert ids32 == ids64, "admission diverged: the active node sets differ"
    assert count32 == count64
    assert _moved_fraction(labels32, labels64) <= 0.005
