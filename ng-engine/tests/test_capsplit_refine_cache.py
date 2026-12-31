"""capsplit's refinement with cached link sums.

`_Parts.refine` rebuilt every claim's per-part link sums on every pass, though a claim's sums
change only when a neighbour (or the claim itself) moves: 1.5 s of a 20k-claim capped genesis.
With `REFINE_CACHE` they are reused until then. The decisions -- and so the split, the membranes
and the snapshot -- must be exactly those of recomputing every visit.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine import replay, snapshot
from cognition.ng_engine._kernel import capsplit
from cognition.ng_engine.pipeline import NGConfig
from cognition.ng_engine.synthetic import planted_nodes


def _graph(n, seed, symmetric=True):
    rng = np.random.default_rng(seed)
    a = sp.random(n, n, density=8.0 / n, random_state=seed, format="csr")
    a.data = 10.0 ** rng.uniform(-3, 0, a.nnz)
    w = (a + a.T) if symmetric else a
    w = sp.csr_matrix(w)
    w.setdiag(0)
    w.eliminate_zeros()
    return w


def _split(w, costs, cap, cached, monkeypatch):
    monkeypatch.setattr(capsplit, "REFINE_CACHE", cached)
    ids = [f"n{i}" for i in range(w.shape[0])]
    out = capsplit.split_membrane(w, ids, costs, cap, beta=0.0)
    return out.parts, out.oversized


@pytest.mark.parametrize("seed", range(6))
def test_cached_refinement_splits_identically(seed, monkeypatch):
    rng = np.random.default_rng(100 + seed)
    w = _graph(400, seed)
    costs = rng.integers(20, 120, w.shape[0]).tolist()
    assert capsplit._structurally_symmetric(w)
    assert _split(w, costs, 1000, True, monkeypatch) == _split(w, costs, 1000, False, monkeypatch)


def test_refine_recomputes_far_fewer_links_with_the_cache(monkeypatch):
    w = _graph(600, 7)
    costs = [50] * w.shape[0]
    counted = {"n": 0}
    real = capsplit._Parts.links

    def counting(self, v):
        counted["n"] += 1
        return real(self, v)

    monkeypatch.setattr(capsplit._Parts, "links", counting)
    _split(w, costs, 1000, False, monkeypatch)
    full, counted["n"] = counted["n"], 0
    _split(w, costs, 1000, True, monkeypatch)
    assert counted["n"] < full                                # the cache was actually used


def test_an_asymmetric_graph_never_uses_the_cache(monkeypatch):
    w = _graph(300, 8, symmetric=False)
    assert not capsplit._structurally_symmetric(w)
    lab = np.zeros(w.shape[0], dtype=np.int64)
    state = capsplit._Parts(lab, np.ones(w.shape[0], dtype=np.int64), 10, capsplit._neighbours(w),
                            symmetric=capsplit._structurally_symmetric(w))
    assert state.symmetric is False


def _digest(cached, monkeypatch):
    monkeypatch.setattr(capsplit, "REFINE_CACHE", cached)
    nodes = planted_nodes(n_membranes=6, per_membrane=40, dim=24, spread=0.3, seed=11,
                          arrival_gap_hours=6.0)[0]
    for x in nodes:
        x.metadata["token_count"] = 100
    t_now = max(x.timestamp for x in nodes) + timedelta(hours=1)
    return snapshot(replay(nodes, [], t_now, replace(NGConfig(), membrane_token_cap=1000)))["digest"]


def test_a_capped_fold_is_byte_identical_cached_or_not(monkeypatch):
    assert _digest(True, monkeypatch) == _digest(False, monkeypatch)
