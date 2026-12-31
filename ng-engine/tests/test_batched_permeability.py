"""Batched membrane permeability.

`_topology.permeability` rescans the whole bonded subgraph for every membrane -- degrees, a COO
copy and a crossing mask over every stored entry -- so under the token cap, where a fold scores
thousands of parts, it cost O(parts x nnz): 2.3 s of a 20k-claim capped genesis.
`_topology.permeabilities` scores every part from one pass and must return the SAME FLOATS, since
permeability feeds membrane strength, engram strength and the weakened/forgotten lineage, all of
which reach the snapshot. These tests pin bit-equality on matrices built to break a careless
rewrite, show that a careless rewrite would in fact differ, and pin fold digests both ways.
"""
from __future__ import annotations

import math
from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine import membrane as MB
from cognition.ng_engine import replay, snapshot
from cognition.ng_engine._kernel import membrane_topology as T
from cognition.ng_engine.pipeline import NGConfig
from cognition.ng_engine.synthetic import planted_nodes


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


def _assert_bit_equal(w, labels, parts, measure=None):
    got = T.permeabilities(w, labels, parts, measure=measure)
    assert sorted(got) == sorted(int(s) for s in parts)
    for s in parts:
        want = T.permeability(w, labels, int(s), measure=measure)
        assert _same(got[int(s)], want), (s, got[int(s)], want)
    return got


def _long_cut(n=600, parts=6, seed=0):
    """Many crossing entries per part, weights spanning 1e-8..1e3: summation order matters here."""
    rng = np.random.default_rng(seed)
    nnz = 40 * n
    rows = rng.integers(0, n, nnz)
    cols = rng.integers(0, n, nnz)
    vals = 10.0 ** rng.uniform(-8, 3, nnz)
    a = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    w = (a + a.T).tocsr()
    labels = rng.integers(-1, parts, n)                      # -1: in no part
    return w, labels


def test_bit_equal_on_a_symmetric_graph_with_long_cuts():
    w, labels = _long_cut()
    _assert_bit_equal(w, labels, range(6))


def test_bit_equal_on_an_unsymmetric_graph_with_negative_degrees():
    rng = np.random.default_rng(1)
    w = sp.random(300, 300, density=0.05, random_state=2, format="csr")
    w.data -= 0.3                                            # some negative weights and degrees
    labels = rng.integers(0, 4, 300)
    _assert_bit_equal(w, labels, range(4))


def test_bit_equal_with_stored_zeros_duplicates_and_unsorted_indices():
    """A CSR the way `effective_W` never builds it -- stored zeros, duplicate (row, col) entries and
    unsorted column indices -- must still score identically, and must come back untouched."""
    rng = np.random.default_rng(3)
    n, per_row = 200, 12
    indptr = np.arange(0, n * per_row + 1, per_row)
    indices = rng.integers(0, n, n * per_row)                 # unsorted, with repeats
    data = rng.uniform(0, 5, n * per_row)
    data[rng.random(n * per_row) < 0.1] = 0.0                 # explicit zeros
    w = sp.csr_matrix((data, indices, indptr), shape=(n, n))
    before = (w.data.copy(), w.indices.copy(), w.indptr.copy())
    labels = rng.integers(0, 5, n)
    _assert_bit_equal(w, labels, range(5))
    assert all(np.array_equal(x, y) for x, y in zip(before, (w.data, w.indices, w.indptr)))


def test_bit_equal_for_empty_full_and_majority_parts_and_a_measure():
    w, _ = _long_cut(seed=4)
    n = w.shape[0]
    labels = np.zeros(n, dtype=int)
    labels[: n // 5] = 1                                     # part 0 holds most of the volume
    _assert_bit_equal(w, labels, [0, 1, 7])                  # 7 has no member
    _assert_bit_equal(w, np.zeros(n, dtype=int), [0])        # one part holds everything
    measure = np.random.default_rng(5).uniform(0.5, 2.0, n) * np.asarray(w.sum(axis=1)).ravel()
    _assert_bit_equal(w, labels, [0, 1], measure=measure)


def test_the_exactness_tests_would_catch_a_careless_rewrite():
    """Summing the cut with bincount, or taking vol(V\\S) as total - vol(S), rounds differently --
    on this fixture at least one part must disagree, or the tests above prove nothing."""
    w, labels = _long_cut(n=2000, parts=8, seed=6)
    coo = w.tocoo()
    lr, lc = labels[coo.row], labels[coo.col]
    d = np.asarray(w.sum(axis=1)).ravel()
    total = float(d.sum())
    cut_differs = vol_differs = False
    for s in range(8):
        cross = (lr == s) != (lc == s)
        exact = float(coo.data[cross].sum())
        sequential = float(np.bincount(np.zeros(int(cross.sum()), dtype=int),
                                       weights=coo.data[cross], minlength=1)[0])
        cut_differs |= exact != sequential
        vol_differs |= float(d[labels != s].sum()) != total - float(d[labels == s].sum())
    assert cut_differs and vol_differs


CAP = 1000
BASE = NGConfig()


def _capped_nodes():
    nodes = planted_nodes(n_membranes=6, per_membrane=40, dim=24, spread=0.3, seed=11,
                          arrival_gap_hours=6.0)[0]
    for x in nodes:
        x.metadata["token_count"] = 100
    return nodes


def _digest(nodes, cfg, batched, monkeypatch):
    monkeypatch.setattr(MB, "BATCHED_PERMEABILITY", batched)
    t_now = max(x.timestamp for x in nodes) + timedelta(hours=1)
    return snapshot(replay(nodes, [], t_now, cfg))["digest"]


@pytest.mark.parametrize("cfg", [replace(BASE, membrane_token_cap=CAP), BASE,
                                 replace(BASE, membrane_fold="flat")],
                         ids=["capped", "recursive", "flat"])
def test_folds_are_byte_identical_batched_or_not(cfg, monkeypatch):
    nodes = _capped_nodes()
    calls = []
    real = T.permeabilities
    monkeypatch.setattr(T, "permeabilities", lambda *a, **k: calls.append(1) or real(*a, **k))
    on = _digest(nodes, cfg, True, monkeypatch)
    assert calls                                             # the batched path actually ran
    off = _digest(nodes, cfg, False, monkeypatch)
    assert on == off


def test_the_parity_check_can_see_one_ulp(monkeypatch):
    """Nudge every batched permeability by one unit in the last place: the digest must move, or
    the parity test above could not see an inexact rewrite."""
    nodes = _capped_nodes()
    cfg = replace(BASE, membrane_token_cap=CAP)
    baseline = _digest(nodes, cfg, True, monkeypatch)
    real = T.permeabilities
    monkeypatch.setattr(T, "permeabilities", lambda *a, **k: {
        s: float(np.nextafter(v, np.inf)) for s, v in real(*a, **k).items()})
    assert _digest(nodes, cfg, True, monkeypatch) != baseline
