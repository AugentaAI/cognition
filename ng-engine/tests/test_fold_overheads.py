"""The fold's fixed overheads, cut without changing what it computes.

Compare four optimizations with their reference implementations.

  * the heat kernel pads its CSR base to n rows, folds the delta of appended bonds into it past a
    tenth of its size, and runs `_apply_L` / `_cheb_step` in place -- against a full build of the
    grown graph, and against the out-of-place arithmetic bit for bit where no merge intervenes;
  * a block of measures propagates column-wise exactly, so per-membrane retention probes batch;
  * `BondGraph.add_many` against the `add` loop the consolidation refresh used to run;
  * `NGState.position` / the gate's nearest position against `ids.index`;
and the whole fold, new paths against old ones.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine import heat as H
from cognition.ng_engine import pipeline as P
from cognition.ng_engine import plasticity as PL
from cognition.ng_engine.contract import Activation, ExpNode
from cognition.ng_engine.heat import (HeatKernel, _cheb_coeffs, _cheb_trim, membrane_retention,
                                      membrane_retention_batch)
from cognition.ng_engine.pipeline import NGConfig, NGState, replay
from cognition.ng_engine.plasticity import BondGraph
from cognition.ng_engine.synthetic import T0


def _random_W(n, density=0.1, seed=0, isolated=()):
    rng = np.random.default_rng(seed)
    a = sp.random(n, n, density=density, random_state=rng, format="csr")
    a.data = 0.05 + a.data
    W = sp.triu(a, k=1)
    W = (W + W.T).tolil()
    for i in isolated:
        W[i, :] = 0
        W[:, i] = 0
    return sp.csr_matrix(W)


def _grown(n_base, n_total, seed, cuts):
    """A kernel built on the first n_base nodes and grown to n_total in batches, the way a fold
    grows it, plus the full graph it should equal."""
    W = _random_W(n_total, seed=seed, isolated=(2,))
    k = HeatKernel(W[:n_base, :n_base])
    coo = sp.triu(W, k=1).tocoo()
    late = [(int(i), int(j), float(w)) for i, j, w in zip(coo.row, coo.col, coo.data)
            if max(i, j) >= n_base]
    lo = n_base
    for hi in list(cuts) + [n_total]:
        edges = [e for e in late if lo <= max(e[0], e[1]) < hi]
        k.append(hi - k.n, [e[0] for e in edges], [e[1] for e in edges], [e[2] for e in edges])
        lo = hi
    return k, W


# --------------------------------------------------------------------------- padded + merged base

def test_merged_kernel_equals_a_full_build(monkeypatch):
    monkeypatch.setattr(H, "_MERGE_MIN", 8)                  # merge often, at this size
    merges = []
    real = HeatKernel._merge_delta
    monkeypatch.setattr(HeatKernel, "_merge_delta", lambda self: (merges.append(self._m),
                                                                  real(self)))
    k, W = _grown(30, 120, seed=4, cuts=range(40, 120, 10))
    assert len(merges) >= 3, "the delta never merged; the test does not cover the merge"
    full = HeatKernel(W)
    assert k.n == full.n == 120
    assert k._W.shape == (120, 120)                          # the base is padded to n rows
    np.testing.assert_allclose(k._d, full._d, rtol=1e-14)
    assert np.array_equal(k._iso, full._iso)
    np.testing.assert_allclose(k._L.toarray(), full._L.toarray(), atol=1e-15)
    rho = np.abs(np.random.default_rng(3).standard_normal(120))
    for t in (0.002, 0.3, 7.0, 40.0):
        a, b = k.propagate(rho, t), full.propagate(rho, t)
        assert np.linalg.norm(a - b) <= 1e-12 * np.linalg.norm(b)


def test_merge_waits_for_a_tenth_of_the_base():
    W = _random_W(300, density=0.2, seed=1)
    k = HeatKernel(W)
    base = k._W_data.size
    assert base // H._MERGE_FRACTION > H._MERGE_MIN, "base too small to test the fraction"
    rng = np.random.default_rng(0)
    k.append(400)
    added = 0
    while added + 2 <= base // H._MERGE_FRACTION:
        i = int(rng.integers(300, 700))
        j = int(rng.integers(300, 700))
        if i == j:
            continue
        k.append(0, [i], [j], [0.5])                         # duplicates sum, as W + W_delta does
        added += 2
        assert k._m == added and k._W_data.size == base      # not merged yet
    while k._m:                                              # past the fraction it merges
        k.append(0, [300], [301 + k._m % 300], [0.5])
    assert k._W_data.size > base


def _apply_L_reference(k, y):
    """The reference arithmetic, out of place."""
    W = k._W_full()
    return k._active * (y - k.d_inv_sqrt * (W @ (k.d_inv_sqrt * y)))


def _cheb_step_reference(k, y, c):
    t_km1 = y
    t_k = _apply_L_reference(k, y) - y
    out = c[0] * t_km1 + c[1] * t_k
    for j in range(2, c.size):
        t_kp1 = 2.0 * (_apply_L_reference(k, t_k) - t_k) - t_km1
        out = out + c[j] * t_kp1
        t_km1, t_k = t_k, t_kp1
    return out


def test_in_place_operator_is_the_out_of_place_one_bit_for_bit():
    """No delta: the in-place `_apply_L` is the same operations in the same order as the
    expression it replaces, so they agree exactly, not to a tolerance."""
    k = HeatKernel(_random_W(80, seed=7, isolated=(3, 50)))
    k.append(5)                                              # padded rows, no bonds
    y = np.random.default_rng(1).standard_normal(85)
    assert np.array_equal(k._apply_L(y), _apply_L_reference(k, y))


@pytest.mark.parametrize("dt", [0.002, 0.7, 20.0])
def test_fused_chebyshev_step_is_the_reference_recurrence(dt):
    """The fused step drops the y - a - y round trip, so it agrees with the reference to rounding
    on every node with bonds; isolated coordinates are left for `propagate` to restore, which it
    does exactly."""
    k = HeatKernel(_random_W(80, seed=7, isolated=(3, 50)))
    k.append(5)
    y = np.random.default_rng(1).standard_normal(85)
    c = _cheb_trim(_cheb_coeffs(dt, int(np.ceil(dt)) + H._CHEB_PAD))
    y0 = y.copy()
    got, want = k._cheb_step(y, c), _cheb_step_reference(k, y, c)
    assert np.array_equal(y, y0), "the step wrote into its input"
    live = ~k._iso
    np.testing.assert_allclose(got[live], want[live], rtol=1e-13, atol=1e-15)
    rho = np.abs(y)
    out = k.propagate(rho, dt)
    assert np.array_equal(out[k._iso], rho[k._iso])         # isolated: identity, exactly
    assert out.sum() == pytest.approx(rho.sum(), rel=1e-13)


# --------------------------------------------------------------------------- block propagate

@pytest.mark.parametrize("with_delta", [False, True], ids=["base", "base+delta"])
def test_block_propagate_equals_column_wise_bit_for_bit(with_delta):
    if with_delta:
        k, _ = _grown(40, 70, seed=2, cuts=(55,))
        assert k._m > 0
    else:
        k = HeatKernel(_random_W(70, seed=2, isolated=(2, 9)))
    rng = np.random.default_rng(5)
    R = np.abs(rng.standard_normal((70, 6)))
    R[:, 2] = 0.0
    R[2, 3] = 4.0                                            # heat on an isolated node
    R[:, 4] *= 1e6                                           # a column with a larger dust floor
    for t in (0.0, 0.01, 1.5, 33.0):
        block = k.propagate(R, t)
        assert block.shape == R.shape
        for j in range(R.shape[1]):
            assert np.array_equal(block[:, j], k.propagate(np.ascontiguousarray(R[:, j]), t)), (t, j)


def test_batched_retention_equals_the_single_impulse_probe(monkeypatch):
    monkeypatch.setattr(H, "RETENTION_BLOCK", 4)             # several blocks, a ragged last one
    k = HeatKernel(_random_W(90, seed=11, isolated=(7,)))
    labels = np.random.default_rng(0).integers(0, 5, size=90)
    sources = [0, 7, 13, 21, 34, 55, 56, 60, 89, 13]         # an isolated source, a repeat
    for t in (0.05, 2.0, 120.0):
        got = membrane_retention_batch(k, labels, sources, t)
        want = [membrane_retention(k, labels, s, [t])[0] for s in sources]
        assert got == want
    assert membrane_retention_batch(k, labels, [], 1.0) == []


# --------------------------------------------------------------------------- add_many

def _graph_with_history():
    g = BondGraph()
    for a, b, s in [("n0", "n1", 0.5), ("n1", "n2", 0.6), ("n3", "n4", 0.4), ("n5", "n6", 0.3)]:
        g.add(a, b, s, T0)
    g.decay_deferred(0.5, 1.5)                               # new bonds are stamped later
    g.graveyard.add(("n7", "n8"))
    return g


BATCH = [("n1", "n0", 0.7),     # existing, reversed, raises semantic
         ("n2", "n1", 0.1),     # existing, lower: kept
         ("n8", "n7", 0.9),     # graveyard: refused
         ("n9", "n2", 0.45),    # new
         ("n2", "n9", 0.55),    # the same new pair again in one batch
         ("n4", "n9", 0.2),     # new
         ("n6", "n5", 0.3)]     # existing, equal


def _snapshot(g):
    m = g._m
    return ([(k, b.a_id, b.b_id, b.semantic, b.phi, b.born_t, b.decay_clock, b.telemetry, b.snn)
             for k, b in g.bonds.items()],
            sorted(g.graveyard), dict(g._row_of), m,
            g._sem[:m].tolist(), g._phi[:m].tolist(), g._stamp[:m].tolist(),
            g._a_ord[:m].tolist(), g._b_ord[:m].tolist(), dict(g._ord))


@pytest.mark.parametrize("mirror", ["valid", "invalid"])
def test_add_many_equals_the_add_loop(mirror):
    loop, many = _graph_with_history(), _graph_with_history()
    for g in (loop, many):
        g.effective_W(sorted({x for k in g.bonds for x in k}))   # populate the mirror
        if mirror == "invalid":
            g._rows_dirty = True
    t = T0 + timedelta(days=1)
    want = [loop.add(a, b, s, t) for a, b, s in BATCH]
    got = many.add_many([e[0] for e in BATCH], [e[1] for e in BATCH], [e[2] for e in BATCH], t)
    assert [x is None for x in got] == [x is None for x in want]
    assert [None if x is None else (x.a_id, x.b_id) for x in got] == \
        [None if x is None else (x.a_id, x.b_id) for x in want]
    assert _snapshot(many) == _snapshot(loop)
    ids = sorted({x for k in loop.bonds for x in k})
    assert (many.effective_W(ids) != loop.effective_W(ids)).nnz == 0


@pytest.mark.parametrize("bad", [[0.5, 0.0], [0.5, float("nan")], [0.5, -1.0]])
def test_add_many_validates_before_writing(bad):
    g = _graph_with_history()
    before = _snapshot(g)
    with pytest.raises(ValueError):
        g.add_many(["n0", "x1"], ["x2", "x3"], bad, T0)
    with pytest.raises(ValueError):
        g.add_many(["n0", "x1"], ["x2", "x1"], [0.5, 0.5], T0)   # self-bond
    assert _snapshot(g) == before


# --------------------------------------------------------------------------- positions

def test_position_equals_ids_index_as_ids_change():
    st = NGState(NGConfig())
    st.ids.extend(["a", "b", "c"])
    assert [st.position(x) for x in st.ids] == [0, 1, 2]
    st.ids.append("d")                                       # grows in place: extended
    st.ids.append("b")                                       # a duplicate: first occurrence wins
    assert st.position("d") == st.ids.index("d") == 3
    assert st.position("b") == st.ids.index("b") == 1
    st.ids = ["d", "c"]                                      # replaced (compaction / restore)
    assert st.position("c") == 1 and st.position("d") == 0
    with pytest.raises(ValueError):
        st.position("a")
    st.ids = ["z"]
    assert st.position("z") == 0


# --------------------------------------------------------------------------- the whole fold

DIM = 32
CFG = NGConfig(k=4, kmax=10, min_membrane_size=2, consolidate_every_days=1.0,
               bond_half_life_days=1.5, heat_half_life_days=1.0,
               preserve_distinct_observations=True)


def _scenario():
    """Three topics streaming in, exact repeats (true droplets) and near repeats (promoted
    droplets), daily recalls of topic A, a forgotten topic B and a rebirth from cold."""
    rng = np.random.default_rng(42)
    anchors = np.eye(DIM)[[0, 8, 16]]

    def near(a, spread=0.25):
        v = a + spread * rng.standard_normal(DIM)
        return v / np.linalg.norm(v)

    nodes = [ExpNode(f"a{i:02d}", f"topic A claim {i}", T0, near(anchors[0])) for i in range(20)]
    nodes += [ExpNode(f"b{i:02d}", f"topic B claim {i}", T0, near(anchors[1])) for i in range(20)]
    for i in range(60):
        ts = T0 + timedelta(hours=6 * (i + 1))
        nodes.append(ExpNode(f"c{i:02d}", f"topic C claim {i}", ts, near(anchors[2])))
        if i % 10 == 3:                                      # an exact repeat: a droplet
            prev = nodes[-1]
            nodes.append(ExpNode(f"c{i:02d}r", prev.text, prev.timestamp, prev.embedding))
        if i % 10 == 7:                                      # same vector, new text: promoted
            prev = nodes[-1]
            nodes.append(ExpNode(f"c{i:02d}p", prev.text + " (again)", ts, prev.embedding))
    acts = [Activation(T0 + timedelta(days=d, hours=1), ["a00", "a01", "a02", "c03r"], 1.0)
            for d in range(1, 16)]
    acts.append(Activation(T0 + timedelta(days=12, hours=2), ["b00"], 1.0))
    return nodes, acts


def _old_paths(monkeypatch):
    """Run the fold through the reference implementations."""
    monkeypatch.setattr(H, "_MERGE_MIN", 10 ** 12)           # never merge the delta
    monkeypatch.setattr(NGState, "position", lambda self, nid: self.ids.index(nid))
    monkeypatch.setattr(P, "_nearest_position", lambda st, a, nid: st.ids.index(nid))
    monkeypatch.setattr(BondGraph, "add_many", lambda self, a_ids, b_ids, sem, t: [
        self.add(a, b, float(s), t) for a, b, s in zip(a_ids, b_ids, sem)])
    monkeypatch.setattr(P, "membrane_retention_batch", lambda k, labels, sources, t: [
        membrane_retention(k, labels, s, [t])[0] for s in sources])


def _fold(monkeypatch, old):
    with monkeypatch.context() as m:
        if old:
            _old_paths(m)
        else:
            m.setattr(H, "_MERGE_MIN", 4)                    # merge at this scale
            m.setattr(H, "_MERGE_FRACTION", 10 ** 6)
        probes = []
        batch = P.membrane_retention_batch
        m.setattr(P, "membrane_retention_batch",
                  lambda *a: (lambda r: (probes.append(r), r)[1])(batch(*a)))
        nodes, acts = _scenario()
        st = replay(nodes, acts, T0 + timedelta(days=16), CFG, retention_probe=True)
    return st, probes


def test_new_paths_fold_like_the_old_ones(monkeypatch):
    merges = []
    real = HeatKernel._merge_delta
    monkeypatch.setattr(HeatKernel, "_merge_delta",
                        lambda self: (merges.append(1), real(self)))
    old, p_old = _fold(monkeypatch, old=True)
    assert not merges
    new, p_new = _fold(monkeypatch, old=False)
    assert merges, "no merge happened; the fold does not cover it"
    assert new.alias and set(new.alias) == set(old.alias), "no droplet; the scenario lost them"
    assert any(i.endswith("p") for i in new.ids), "no promoted droplet; the scenario lost them"
    assert len(new.cold) > 0

    assert new.ids == old.ids
    assert new.alias == old.alias
    assert set(new.cold.nodes) == set(old.cold.nodes)
    assert list(new.bonds.bonds) == list(old.bonds.bonds)    # same bonds, same order
    assert new.bonds.graveyard == old.bonds.graveyard
    assert new.ever_bonded == old.ever_bonded
    assert new.label_of == old.label_of
    np.testing.assert_allclose(new.heat.h, old.heat.h, rtol=1e-12, atol=1e-15)
    for key, b in old.bonds.bonds.items():
        nb = new.bonds.bonds[key]
        assert nb.semantic == b.semantic
        assert nb.phi == pytest.approx(b.phi, rel=1e-12)
    assert len(p_new) == len(p_old) and sum(map(len, p_new)) > 1
    for a, b in zip(p_new, p_old):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15)
