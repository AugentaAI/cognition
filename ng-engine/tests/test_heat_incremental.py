"""The growable heat kernel and the trimmed Chebyshev series.

The comparisons cover the following cases.

  * the trimmed series against the exact operator exponential;
  * `HeatKernel.append` against a kernel built from scratch on the grown graph;
  * a whole fold -- arrivals, recalls with Hebbian reinforcement, bond decay, forgetting and a
    rebirth -- grown incrementally against the same fold rebuilt per admission.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

from cognition.ng_engine import heat as H
from cognition.ng_engine import instrument
from cognition.ng_engine import pipeline as P
from cognition.ng_engine.contract import Activation, ExpNode
from cognition.ng_engine.heat import (HeatKernel, _CHEB_PAD, _cheb_coeffs, _cheb_trim,
                                      normalized_laplacian_sym)
from cognition.ng_engine.interpret import HeatEventProfile
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import T0


def _random_W(n, density=0.12, seed=0, isolated=()):
    rng = np.random.default_rng(seed)
    a = sp.random(n, n, density=density, random_state=rng, format="csr")
    a.data = 0.05 + a.data                                   # strictly positive weights
    W = sp.triu(a, k=1)
    W = (W + W.T).tolil()
    for i in isolated:
        W[i, :] = 0
        W[:, i] = 0
    return sp.csr_matrix(W)


def _exact(W, rho, t):
    """D^{1/2} expm(-t L_sym) D^{-1/2} rho, isolated nodes inert (d := 1), densely."""
    W = sp.csr_matrix(W)
    d = np.asarray(W.sum(axis=1)).ravel()
    ds = np.sqrt(np.where(d > 0, d, 1.0))
    L = normalized_laplacian_sym(W)
    return ds * (sla.expm(-t * L) @ (rho / ds))


# --------------------------------------------------------------------------- trimmed series

def test_trim_keeps_a_prefix_of_at_least_two_terms():
    for t in (0.0, 1e-6, 0.002, 0.5, 7.0, 20.0):
        c = _cheb_coeffs(t, int(np.ceil(t)) + _CHEB_PAD)
        tc = _cheb_trim(c)
        assert 2 <= tc.size <= c.size
        assert np.array_equal(tc, c[:tc.size])               # a prefix, not a re-fit


def test_trim_drops_the_dead_tail_at_per_event_timescales():
    # a genesis evolves heat once per EVENT: dt is a fraction of a day
    c = _cheb_coeffs(0.002, 1 + _CHEB_PAD)
    assert c.size == 18 and _cheb_trim(c).size <= 8
    # at the largest single-expansion step nothing material is dropped
    c20 = _cheb_coeffs(20.0, 20 + _CHEB_PAD)
    dropped = np.abs(c20[_cheb_trim(c20).size:]).sum()
    assert dropped <= H._CHEB_TAIL_RTOL * abs(c20[0])


@pytest.mark.parametrize("t", [1e-4, 1e-3, 0.01, 0.1, 1.0, 7.0, 20.0, 50.0])
def test_trimmed_propagation_is_the_untrimmed_one_and_matches_the_exponential(t, monkeypatch):
    W = _random_W(40, seed=3, isolated=(5, 17))
    rho = np.abs(np.random.default_rng(1).standard_normal(40))
    got = HeatKernel(W).propagate(rho, t)
    monkeypatch.setattr(H, "_cheb_trim", lambda c: c)
    untrimmed = HeatKernel(W).propagate(rho, t)
    # The dropped tail is below unit roundoff and can move the last bit or two.
    np.testing.assert_allclose(got, untrimmed, rtol=1e-15, atol=1e-15 * np.abs(rho).max())
    # and the series is the exponential (split factors at t > 20 each add their own ~1e-14)
    want = np.clip(_exact(W, rho, t), 0.0, None)
    assert np.linalg.norm(got - want) <= 1e-12 * np.linalg.norm(want)


# --------------------------------------------------------------------------- append

def _grow(n_base, n_total, seed=0):
    """A graph on n_total nodes, and the order in which a fold would have grown it: a base on the
    first n_base nodes, then batches each adding nodes and bonds (some to the base, some among
    the new nodes, one waking an isolated base node)."""
    W = _random_W(n_total, density=0.1, seed=seed, isolated=(3,)).tolil()
    W[3, n_base] = W[n_base, 3] = 0.7                        # isolated base node gets a bond later
    W = sp.csr_matrix(W)
    base = W[:n_base, :n_base]
    coo = sp.triu(W, k=1).tocoo()
    late = [(int(i), int(j), float(w)) for i, j, w in zip(coo.row, coo.col, coo.data)
            if max(i, j) >= n_base]
    return W, base, late


def _append_in_batches(k, n_base, n_total, late, cuts):
    lo = n_base
    for hi in list(cuts) + [n_total]:
        edges = [e for e in late if lo <= max(e[0], e[1]) < hi]
        k.append(hi - k.n, [e[0] for e in edges], [e[1] for e in edges], [e[2] for e in edges])
        lo = hi


def test_append_matches_a_full_build_of_the_grown_graph():
    W, base, late = _grow(40, 64, seed=5)
    grown = HeatKernel(base)
    _append_in_batches(grown, 40, 64, late, cuts=(47, 55))
    full = HeatKernel(W)
    assert grown.n == full.n == 64
    np.testing.assert_allclose(grown._d, full._d, rtol=1e-14)
    assert np.array_equal(grown._iso, full._iso)
    np.testing.assert_allclose(grown._L.toarray(), full._L.toarray(), atol=1e-15)
    np.testing.assert_allclose(grown.eigenvalues(6), full.eigenvalues(6), atol=1e-12)
    rho = np.abs(np.random.default_rng(2).standard_normal(64))
    for t in (0.002, 0.3, 7.0):
        a, b = grown.propagate(rho, t), full.propagate(rho, t)
        assert np.linalg.norm(a - b) <= 1e-12 * np.linalg.norm(b)


def test_append_invalidates_the_cached_operator_and_spectrum():
    W, base, late = _grow(30, 40, seed=9)
    k = HeatKernel(base)
    before_L, before_vals = k._L, k.eigenvalues(4)
    _append_in_batches(k, 30, 40, late, cuts=())
    assert k._L.shape == (40, 40) and k._L is not before_L
    np.testing.assert_allclose(k.eigenvalues(4), HeatKernel(W).eigenvalues(4), atol=1e-12)
    assert not np.allclose(k.eigenvalues(4), before_vals)


def test_append_nodes_only_keeps_them_inert():
    k = HeatKernel(_random_W(10, seed=1))
    k.append(3)
    assert k.n == 13 and k._iso[-3:].all()
    rho = np.ones(13)
    out = k.propagate(rho, 2.0)
    assert np.array_equal(out[-3:], rho[-3:])                # isolated: identity action, exactly


@pytest.mark.parametrize("bad", [
    dict(new_nodes=-1),
    dict(rows=[0], cols=[0], weights=[1.0]),                 # self-bond
    dict(rows=[0], cols=[99], weights=[1.0]),                # endpoint outside the kernel
    dict(rows=[0], cols=[1], weights=[0.0]),                 # non-positive weight
    dict(rows=[0], cols=[1], weights=[np.inf]),
    dict(rows=[0, 1], cols=[1], weights=[1.0]),              # misaligned
])
def test_append_rejects_what_it_cannot_express(bad):
    with pytest.raises(ValueError):
        HeatKernel(_random_W(6, seed=2)).append(**bad)


# --------------------------------------------------------------------------- a whole fold

DIM = 32
CFG = NGConfig(k=4, kmax=10, min_membrane_size=2, consolidate_every_days=1.0,
               bond_half_life_days=1.5, heat_half_life_days=1.0,
               preserve_distinct_observations=True)


def _near(anchor, rng, spread=0.25):
    v = anchor + spread * rng.standard_normal(DIM)
    return v / np.linalg.norm(v)


def _scenario():
    """Topics A and B land at T0; topic C streams in every 6h, so most arrivals are sparks onto a
    kernel whose bonds have already decayed for hours (`decay_days` > 0). A is recalled daily
    (Hebbian reinforcement), B never is -- it decays out to cold storage -- and a recall of b00 on
    day 12 reborns it."""
    rng = np.random.default_rng(42)
    anchors = np.eye(DIM)[[0, 8, 16]]
    nodes = [ExpNode(f"a{i:02d}", f"topic A claim {i}", T0, _near(anchors[0], rng))
             for i in range(20)]
    nodes += [ExpNode(f"b{i:02d}", f"topic B claim {i}", T0, _near(anchors[1], rng))
              for i in range(20)]
    nodes += [ExpNode(f"c{i:02d}", f"topic C claim {i}", T0 + timedelta(hours=6 * (i + 1)),
                      _near(anchors[2], rng)) for i in range(60)]
    acts = [Activation(T0 + timedelta(days=d, hours=1), ["a00", "a01", "a02"], 1.0)
            for d in range(1, 16)]
    acts.append(Activation(T0 + timedelta(days=12, hours=2), ["b00"], 1.0))
    return nodes, acts


def _fold(monkeypatch, incremental, cfg=CFG):
    monkeypatch.setattr(P, "INCREMENTAL_HEAT", incremental)
    nodes, acts = _scenario()
    with instrument.profile() as prof:
        st = replay(nodes, acts, T0 + timedelta(days=16), cfg)
    return st, prof.report()["stages"]


@pytest.mark.parametrize("snn_k", [0, 6], ids=["cosine", "shared-neighbour"])
def test_incremental_fold_matches_rebuild_per_admission(monkeypatch, snn_k):
    """With shared-neighbour reweighting on a spark bond appended to the live kernel
    must carry its provisional factor, or heat diffuses over a weight no rebuild would use."""
    cfg = replace(CFG, snn_k=snn_k)
    old, s_old = _fold(monkeypatch, incremental=False, cfg=cfg)
    new, s_new = _fold(monkeypatch, incremental=True, cfg=cfg)
    if snn_k:
        assert any(b.snn < 1.0 for b in new.bonds.bonds.values()), "the factor never applied"

    # the scenario really exercised what it claims to
    reborn = [e for e in new.chronicle.entries if isinstance(e, HeatEventProfile) and e.reborn]
    assert reborn, "no rebirth happened; the scenario no longer covers re-admission"
    assert len(new.cold) > 0, "nothing was forgotten; the scenario no longer covers detachment"

    assert new.ids == old.ids
    assert set(new.cold.nodes) == set(old.cold.nodes)
    assert set(new.bonds.bonds) == set(old.bonds.bonds)
    assert new.label_of == old.label_of
    np.testing.assert_allclose(new.heat.h, old.heat.h, rtol=1e-12, atol=1e-15)
    for key, b in old.bonds.bonds.items():
        assert new.bonds.bonds[key].phi == pytest.approx(b.phi, rel=1e-12)

    # and it did so without rebuilding per admission
    builds = s_new["kernel_eigensolve"]["calls"]
    assert s_new["kernel_append"]["calls"] > 0
    assert builds < s_old["kernel_eigensolve"]["calls"] / 2


def test_reinforced_phi_still_reaches_the_kernel_at_the_next_admission(monkeypatch):
    """Cadence discipline: a recall does not rebuild the kernel, but the next admission must see
    the reinforced phi -- an append there would silently carry the pre-recall weights."""
    monkeypatch.setattr(P, "INCREMENTAL_HEAT", True)
    nodes, acts = _scenario()
    recall = acts[0]
    st = replay(nodes[:45], [], recall.timestamp - timedelta(hours=1), CFG)
    k_before = st._kernel
    P._on_activation(st, recall, recall.timestamp)
    assert st._kernel is k_before                            # the recall itself rebuilds nothing
    assert st._phi_stale                                     # ...but A's bonds were reinforced
    nxt = ExpNode("z00", "topic A late claim", recall.timestamp + timedelta(hours=1),
                  nodes[0].embedding)
    P._on_arrival(st, nxt, nxt.timestamp, P.PassthroughEmbedder())
    assert st.ids[-1] == "z00" and st._kernel_bonds          # admitted as a spark, bonds queued
    P._advance(st, nxt.timestamp + timedelta(hours=1))      # the next event brings the kernel up
    assert st._kernel is not k_before and not st._phi_stale  # a rebuild, not an append
    W = st.bonds.effective_W(st.ids)
    np.testing.assert_allclose(st._kernel._L.toarray(), HeatKernel(W)._L.toarray(), atol=1e-15)
