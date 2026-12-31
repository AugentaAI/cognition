"""The binned heat clock.

A per-event field propagates the whole graph at every arrival; a binned one queues deposits with
their times and evolves once per bin, each deposit still diffusing for exactly its own elapsed
time. These tests pin what that claims:

  * `HeatKernel.propagate_sources` is the sum of separate propagations, in one pass;
  * on a graph that does not change inside a bin, binning is EXACT (to rounding): the graph is
    the only thing it coarsens;
  * an open bin cannot be read, and every reader in the pipeline closes it first;
  * a whole fold keeps its structure and its heat, and a resume chain equals its genesis;
  * the knob off hashes and folds as before.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine import heat as H
from cognition.ng_engine import pipeline as P
from cognition.ng_engine.contract import Activation, ExpNode
from cognition.ng_engine.heat import HeatField, HeatKernel
from cognition.ng_engine.persistence import snapshot
from cognition.ng_engine.pipeline import NGConfig, config_dict, replay
from cognition.ng_engine.synthetic import T0


def _random_W(n, density=0.12, seed=0, isolated=()):
    rng = np.random.default_rng(seed)
    a = sp.random(n, n, density=density, random_state=rng, format="csr")
    a.data = 0.05 + a.data
    W = sp.triu(a, k=1)
    W = (W + W.T).tolil()
    for i in isolated:
        W[i, :] = 0
        W[:, i] = 0
    return sp.csr_matrix(W)


# --------------------------------------------------------------------------- the kernel pass

def test_propagate_sources_is_the_sum_of_separate_propagations():
    k = HeatKernel(_random_W(80, seed=3, isolated=(5, 17)))
    rho = np.random.default_rng(0).uniform(0.0, 1.0, 80)
    pos = [0, 5, 9, 9, 40, 79]
    amt = [0.7, 0.3, 0.2, 0.5, 1.0, 0.1]
    tau = [1.3, 0.4, 0.0, 0.9, 2.0, 1.99]
    got = k.propagate_sources(rho, 2.0, pos, amt, tau)
    want = k.propagate(rho, 2.0)
    for p, a, s in zip(pos, amt, tau):
        want = want + k.propagate(k.impulse(p, a), s)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)
    assert got.sum() == pytest.approx(rho.sum() + sum(amt), rel=1e-12)      # conservation
    assert got[5] == rho[5] + 0.3 and got[17] == rho[17]                       # isolated: inert


def test_propagate_sources_refuses_what_one_pass_cannot_do():
    k = HeatKernel(_random_W(10, seed=1))
    with pytest.raises(ValueError):
        k.propagate_sources(np.zeros(10), 1.0, [0], [1.0], [1.5])              # longer than t
    with pytest.raises(ValueError):
        k.propagate_sources(np.zeros(10), H._CHEB_T_STEP + 1, [], [], [])     # two factors
    with pytest.raises(ValueError):
        k.propagate_sources(np.zeros(10), 1.0, [10], [1.0], [0.5])             # off the graph


# --------------------------------------------------------------------------- the field

def _drive(fields, kernel, seed, steps=40, capacity=None):
    """The same events into a per-event field and a binned one; returns what each received."""
    rng = np.random.default_rng(seed)
    exact, binned = fields
    n = exact.h.size
    for _ in range(steps):
        dt = 0.0 if rng.uniform() < 0.2 else float(rng.uniform(0.0, 0.12))
        exact.evolve(dt, kernel)
        binned.advance(dt, lambda: kernel)
        pos = list(rng.integers(0, n, rng.integers(1, 4)))
        amt = list(rng.uniform(0.0, 1.0, len(pos)))
        r1 = exact.deposit(pos, amt, capacity)
        r2 = binned.deposit(pos, amt, capacity)
        np.testing.assert_allclose(r2, r1, rtol=1e-12)
        assert binned.total == pytest.approx(exact.total, rel=1e-12)


@pytest.mark.parametrize("capacity", [None, 40.0], ids=["additive", "saturating"])
def test_binning_is_exact_on_a_graph_that_does_not_change(capacity):
    """Every deposit diffuses and decays for exactly its own time; with the graph fixed, the
    binned field equals the per-event one to rounding, bins closing mid-run included."""
    k = HeatKernel(_random_W(60, seed=2, isolated=(3,)))
    exact = HeatField(60, half_life_days=2.0, diffusion_rate=1.0)
    binned = HeatField(60, half_life_days=2.0, diffusion_rate=1.0, bin_days=1.0)
    _drive((exact, binned), k, seed=4, capacity=capacity)
    binned.flush(k)
    np.testing.assert_allclose(binned.h, exact.h, rtol=1e-11, atol=1e-14)


def test_a_gap_longer_than_one_factor_closes_the_bin_then_evolves_across_it():
    k = HeatKernel(_random_W(30, seed=5))
    exact = HeatField(30, half_life_days=40.0)
    binned = HeatField(30, half_life_days=40.0, bin_days=0.5)
    for f in (exact, binned):
        f.inject(4, 1.0)
    exact.evolve(0.2, k)
    binned.advance(0.2, lambda: k)
    for f in (exact, binned):
        f.inject(9, 0.5)
    exact.evolve(30.0, k)                       # t = 30 > _CHEB_T_STEP: split factors
    binned.advance(30.0, lambda: k)
    assert not binned.stale
    np.testing.assert_allclose(binned.h, exact.h, rtol=1e-11, atol=1e-14)


def test_an_open_bin_cannot_be_read():
    f = HeatField(3, bin_days=1.0)
    f.inject(0, 1.0)
    assert f.stale
    with pytest.raises(RuntimeError):
        f.h
    with pytest.raises(RuntimeError):
        f.remove_nodes([1])                     # positions move: the bin must be closed first
    f.flush(None)
    assert not f.stale and f.h[0] == 1.0 and f.total == 1.0
    with pytest.raises(RuntimeError):
        f.evolve(1.0, None)                     # a binned field moves with advance()
    with pytest.raises(RuntimeError):
        HeatField(3).advance(1.0, lambda: None)  # ...and a per-event one with evolve()


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), True])
def test_the_bin_must_be_a_finite_nonnegative_number(bad):
    with pytest.raises(ValueError):
        HeatField(2, bin_days=bad)
    with pytest.raises(ValueError):
        NGConfig(heat_bin_days=bad)


def test_the_knob_off_hashes_as_before():
    assert "heat_bin_days" not in config_dict(NGConfig())
    assert config_dict(NGConfig(heat_bin_days=4 / 24))["heat_bin_days"] == 4 / 24


# --------------------------------------------------------------------------- a whole fold

DIM = 32
CFG = NGConfig(k=4, kmax=10, min_membrane_size=2, consolidate_every_days=1.0,
               bond_half_life_days=1.5, heat_half_life_days=1.0,
               preserve_distinct_observations=True)
BINNED = replace(CFG, heat_bin_days=4 / 24)
END = 6


def _near(anchor, rng, spread=0.25):
    v = anchor + spread * rng.standard_normal(DIM)
    return v / np.linalg.norm(v)


def _scenario(with_recalls):
    """Topics A and B land at T0; topic C streams in every 30 minutes, so a 4-hour bin holds
    eight arrivals and most bonds a bin diffuses over are spark bonds born inside it."""
    rng = np.random.default_rng(7)
    anchors = np.eye(DIM)[[0, 8, 16]]
    nodes = [ExpNode(f"a{i:02d}", f"topic A claim {i}", T0, _near(anchors[0], rng))
             for i in range(20)]
    nodes += [ExpNode(f"b{i:02d}", f"topic B claim {i}", T0, _near(anchors[1], rng))
              for i in range(20)]
    nodes += [ExpNode(f"c{i:03d}", f"topic C claim {i}", T0 + timedelta(minutes=30 * (i + 1)),
                      _near(anchors[2], rng)) for i in range(48 * (END - 1))]
    acts = ([Activation(T0 + timedelta(days=d, hours=1), ["a00", "a01", "a02"], 1.0)
             for d in range(1, END)] if with_recalls else [])
    return nodes, acts


def test_a_binned_fold_keeps_the_structure_and_the_heat():
    """Without recalls heat never reaches the bonds, so structure is identical; heat is
    redistributed only slightly (spark bonds counted from the start of their bin). Deposits and
    decay are identical, so the totals differ only by the heat on the nodes the forgetting sweep
    detaches, which leaves with them. And the bins do coarsen the clock: far fewer passes than
    arrivals."""
    nodes, _ = _scenario(with_recalls=False)
    t_end = T0 + timedelta(days=END)
    exact = replay(nodes, [], t_end, CFG)
    calls = {"n": 0}
    real = HeatKernel.propagate_sources

    def counted(self, *a, **kw):
        calls["n"] += 1
        return real(self, *a, **kw)
    try:
        HeatKernel.propagate_sources = counted
        binned = replay(nodes, [], t_end, BINNED)
    finally:
        HeatKernel.propagate_sources = real
    assert calls["n"] < len(nodes) / 4, f"{calls['n']} passes for {len(nodes)} arrivals"

    assert binned.ids == exact.ids and binned.label_of == exact.label_of
    assert set(binned.bonds.bonds) == set(exact.bonds.bonds)
    assert all(binned.bonds.bonds[k].phi == b.phi for k, b in exact.bonds.bonds.items())
    assert len(exact.cold) > 0, "the scenario must detach, or the total check below is trivial"
    assert binned.heat.total == pytest.approx(exact.heat.total, rel=1e-3)
    ex = {e.engram_id: e.heat for e in exact.ledger.living()}
    bi = {e.engram_id: e.heat for e in binned.ledger.living()}
    assert ex.keys() == bi.keys()
    worst = max(abs(bi[k] - ex[k]) / ex[k] for k in ex if ex[k] > 0)
    assert 0 < worst < 0.02, f"engram heat moved by {worst:.2%}"


def test_a_recall_reads_a_closed_bin():
    """A recall closes the bin before it deposits or reinforces, so it sees heat at its own
    time; the totals it records match the per-event fold's (to the heat detachment removes)."""
    nodes, acts = _scenario(with_recalls=True)
    t_end = T0 + timedelta(days=END)
    exact = replay(nodes, acts, t_end, CFG)
    binned = replay(nodes, acts, t_end, BINNED)
    te = [e.total_heat_after for e in exact.chronicle.entries if hasattr(e, "total_heat_after")]
    tb = [e.total_heat_after for e in binned.chronicle.entries if hasattr(e, "total_heat_after")]
    assert len(tb) == len(acts) and tb == pytest.approx(te, rel=1e-3)
    assert sum(b.reinforcements for b in binned.bonds.bonds.values()) > 0


@pytest.mark.parametrize("with_recalls", [False, True], ids=["arrivals", "recalls"])
def test_a_resume_chain_equals_its_genesis(with_recalls):
    """Checkpoints are taken at consolidations, where the bin is closed, and a restored field
    owes nothing: the chain sees the same bins, appends and flushes as one genesis replay.

    On test_knn_persistence's scenario, where the per-event chain is byte-identical (a denser
    stream, like `_scenario` above, already breaks that for the per-event field at ~1e-15 in
    phi, with or without bins), with a 1-day bin so every bin holds several arrivals."""
    from test_knn_persistence import CFG as KNN_CFG, END as KNN_END, _chain
    from test_knn_persistence import _scenario as knn_scenario
    cfg = replace(KNN_CFG, heat_bin_days=1.0)
    nodes, acts = knn_scenario(with_recalls)
    genesis = replay(nodes, acts, T0 + timedelta(days=KNN_END), cfg)
    state = _chain(nodes, acts, (4, 8, 12, KNN_END), cfg)
    if not with_recalls:
        assert snapshot(state)["digest"] == snapshot(genesis)["digest"]
    else:
        # As for the per-event field (test_knn_persistence), recalls leave rounding between a
        # chain and its genesis; structure must match exactly.
        assert state.ids == genesis.ids and state.label_of == genesis.label_of
        assert sorted(state.cold.nodes) == sorted(genesis.cold.nodes)
        assert np.abs(state.heat.h - genesis.heat.h).max() <= 1e-12


def test_a_snapshot_mid_bin_closes_it():
    nodes, _ = _scenario(with_recalls=False)
    t = T0 + timedelta(days=2)
    state = replay(nodes, [], t, BINNED)
    P._advance(state, t + timedelta(hours=1))
    state.heat.inject(0, 1.0)
    assert state.heat.stale
    d = snapshot(state)
    assert not state.heat.stale
    assert d["heat"]["h"] == [float(x) for x in state.heat.h]
