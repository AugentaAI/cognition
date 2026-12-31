"""Shared-nearest-neighbour bond reweighting: the kernel factor, the bond factor it
writes, and the guarantees around it.

The reweighting is OPT-IN (`NGConfig.snn_k = 0` by default), and the standing promises are:
  * off, a fold preserves the original snapshot and serialized configuration;
  * on, every bond between active nodes carries a factor in [snn_floor, 1], W_eff stays symmetric
    and nonnegative, and the fold is deterministic and survives snapshot / resume exactly.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import timedelta

import numpy as np
import pytest

from cognition.ng_engine._kernel import weights
from cognition.ng_engine._kernel.knn import topk_symmetric
from cognition.ng_engine.contract import ExpNode
from cognition.ng_engine.persistence import embedding_source_from, restore, resume, snapshot
from cognition.ng_engine.pipeline import (OPT_IN_DEFAULTS, NGConfig, NGState, config_dict,
                                          replay)
from cognition.ng_engine.plasticity import BondGraph
from cognition.ng_engine.synthetic import T0
from ng_engine_corpus import clustered_unit_vectors

DIM = 32


# ----------------------------------------------------------------------------- the kernel factor
def test_factor_counts_shared_third_parties_over_k():
    # 0, 1, 2 see each other; 3 and 4 see only each other (and pad with -1)
    nb = np.array([[1, 2, 9], [0, 2, 9], [0, 1, 9], [4, -1, 9], [3, -1, 9]])
    f = weights.shared_neighbour_factor(nb, np.array([0, 0, 3]), np.array([1, 3, 4]), k=2,
                                        floor=0.1)
    # (0,1) share {2}; (0,3) share nothing; (3,4) list each other but share no third party.
    # Column 2 (the 9s) is beyond k and must not be read.
    assert f.tolist() == [0.5, 0.1, 0.1]


def test_factor_is_symmetric_and_bounded_on_a_real_graph():
    x = clustered_unit_vectors(400, dim=24, seed=2)
    nb, _ = topk_symmetric(x, 10)
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 400, 500), rng.integers(0, 400, 500)
    fab = weights.shared_neighbour_factor(nb, a, b, 10, 0.05)
    assert np.array_equal(fab, weights.shared_neighbour_factor(nb, b, a, 10, 0.05))
    assert fab.min() >= 0.05 and fab.max() <= 1.0


def test_factor_separates_bonds_that_cosine_barely_does():
    """The reason it exists: on anisotropic clustered vectors (the fixture's stand-in for BGE-M3)
    a bond's cosine is nearly the same inside a cluster as across one, while its endpoints'
    neighbourhood overlap is several times larger inside. Measured here: cosine 0.78 vs 0.75,
    factor 0.24 vs 0.07."""
    x, label = clustered_unit_vectors(600, dim=32, clusters=6, seed=4, noise=0.6,
                                      return_labels=True)
    w = weights.build_weights(x, k=5, kernel="cosine").tocoo()
    nb, _ = topk_symmetric(x, 10)
    f = weights.shared_neighbour_factor(nb, w.row, w.col, 10, 0.0)
    inside = label[w.row] == label[w.col]
    assert inside.any() and (~inside).any()
    assert w.data[inside].mean() < 1.1 * w.data[~inside].mean()
    assert f[inside].mean() > 2 * f[~inside].mean()


@pytest.mark.parametrize("kw", [{"k": 0, "floor": 0.0}, {"k": 3, "floor": -0.1},
                                {"k": 3, "floor": 1.5}])
def test_factor_rejects_bad_parameters(kw):
    with pytest.raises(ValueError):
        weights.shared_neighbour_factor(np.zeros((2, 3), int), np.array([0]), np.array([1]), **kw)


def test_factor_rejects_misaligned_pairs():
    with pytest.raises(ValueError):
        weights.shared_neighbour_factor(np.zeros((3, 2), int), np.array([0, 1]), np.array([1]),
                                        k=2, floor=0.0)


# ----------------------------------------------------------------------------- the bond factor
def _graph():
    g = BondGraph()
    g.add("a", "b", 0.8, T0)
    g.add("b", "c", 0.6, T0)
    g.add("c", "d", 0.5, T0)
    return g


def test_the_factor_is_one_by_default_and_changes_nothing():
    g = _graph()
    assert all(b.snn == 1.0 for b in g.bonds.values())
    w = g.effective_W(["a", "b", "c", "d"]).toarray()
    assert w[0, 1] == 0.8 and w[1, 2] == 0.6 and w[2, 3] == 0.5


def test_set_snn_scales_the_bond_in_the_matrix_and_on_the_object():
    g = _graph()
    g.effective_W(["a", "b", "c", "d"])                 # populate the mirror first
    b = g.bonds[("a", "b")]
    g.set_snn(b, 0.25)
    assert b.effective == pytest.approx(0.2)
    assert g.effective_W(["a", "b", "c", "d"]).toarray()[0, 1] == pytest.approx(0.2)


def test_set_snn_factors_rewrites_live_bonds_and_leaves_cold_ones():
    g = _graph()
    seen = []

    def factor(a, b):
        seen.append((a.tolist(), b.tolist()))
        return np.full(a.size, 0.5)

    # "d" is in cold storage: its bond keeps the factor it had
    assert g.set_snn_factors(["a", "b", "c"], factor) == 2
    assert g.bonds[("a", "b")].snn == 0.5 and g.bonds[("b", "c")].snn == 0.5
    assert g.bonds[("c", "d")].snn == 1.0
    w = g.effective_W(["a", "b", "c"]).toarray()
    assert w[0, 1] == pytest.approx(0.4) and w[1, 2] == pytest.approx(0.3)
    assert sorted(sum(seen[0], [])) == [0, 1, 1, 2]     # positions in ids, both bonds


# ----------------------------------------------------------------------------- the config
def test_config_validates_the_knobs():
    with pytest.raises(ValueError):
        NGConfig(snn_k=-1)
    with pytest.raises(ValueError):
        NGConfig(snn_floor=1.5)


def test_off_knobs_are_left_out_of_the_canonical_config():
    off = config_dict(NGConfig())
    assert not set(OPT_IN_DEFAULTS) & set(off)
    assert off == {k: v for k, v in asdict(NGConfig()).items() if k not in OPT_IN_DEFAULTS}
    on = config_dict(NGConfig(snn_k=10))
    assert on["snn_k"] == 10


def test_the_off_values_are_the_field_defaults():
    """A snapshot or job that omits a knob decodes to the field default, so that default must be
    the value `config_dict` drops -- otherwise omission would silently change the config."""
    defaults = asdict(NGConfig())
    assert all(defaults[k] == v for k, v in OPT_IN_DEFAULTS.items())


def test_buckets_are_wide_enough_for_the_shared_neighbourhood():
    assert NGState(NGConfig()).knn.width == 5 + 5
    assert NGState(NGConfig(snn_k=12)).knn.width == 12 + 5


# ----------------------------------------------------------------------------- through a fold
def _near(anchor, rng, spread):
    v = anchor + spread * rng.standard_normal(DIM)
    return v / np.linalg.norm(v)


def _corpus():
    """Two topics arriving over three weeks, plus claims halfway between them."""
    rng = np.random.default_rng(7)
    a, b = np.eye(DIM)[0], np.eye(DIM)[5]
    nodes = []
    for i in range(60):
        anchor, name = (a, "a") if i % 2 == 0 else (b, "b")
        nodes.append(ExpNode(f"{name}{i:02d}", f"topic {name} claim {i}",
                             T0 + timedelta(hours=8 * i), _near(anchor, rng, 0.35)))
    for i in range(6):
        mid = (a + b) / np.linalg.norm(a + b)
        nodes.append(ExpNode(f"m{i:02d}", f"bridge claim {i}", T0 + timedelta(hours=8 * i + 4),
                             _near(mid, rng, 0.35)))
    return sorted(nodes, key=lambda n: n.timestamp)


CFG_ON = NGConfig(snn_k=10, snn_floor=0.05, preserve_distinct_observations=True)
T_END = T0 + timedelta(days=21)


def test_default_fold_snapshots_without_any_trace_of_the_factor():
    snap = snapshot(replay(_corpus(), [], T_END, NGConfig(preserve_distinct_observations=True)))
    assert "snn" not in snap["bonds"]                    # the column is written only when used
    assert not set(OPT_IN_DEFAULTS) & set(snap["cfg"])


def test_enabled_fold_weights_every_live_bond_in_range():
    st = replay(_corpus(), [], T_END, CFG_ON)
    live = [b for b in st.bonds.bonds.values() if b.a_id in st.nodes and b.b_id in st.nodes]
    assert live
    f = np.array([b.snn for b in live])
    assert f.min() >= CFG_ON.snn_floor and f.max() <= 1.0
    assert (f < 1.0).any()
    w = st.bonds.effective_W(st.ids)
    assert abs(w - w.T).max() == 0.0 and w.min() >= 0.0


def test_enabled_fold_is_deterministic():
    one = snapshot(replay(_corpus(), [], T_END, CFG_ON))
    two = snapshot(replay(_corpus(), [], T_END, CFG_ON))
    assert one["digest"] == two["digest"]


def test_enabled_snapshot_round_trips_the_factor_exactly():
    st = replay(_corpus(), [], T_END, CFG_ON)
    again = restore(json.loads(json.dumps(snapshot(st))), embedding_source=embedding_source_from(st))
    assert again.cfg.snn_k == CFG_ON.snn_k
    assert (again.bonds.effective_W(again.ids) != st.bonds.effective_W(st.ids)).nnz == 0


def test_enabled_resume_chain_matches_genesis_to_rounding():
    """Spark bonds born between consolidations take a provisional factor from the buckets as last
    refreshed, and a resume restores those buckets, so a chain checkpointed at cadence instants
    reproduces the genesis fold: same structure, same factors. Values are compared to 1e-12
    because THIS corpus already drifts by one ulp in phi with the reweighting OFF (arrivals between
    ticks accrue deferred decay in a different order across a resume); the byte-for-byte guarantee
    is pinned on the kNN suite's scenario, with the reweighting on, in test_knn_persistence.py."""
    nodes = _corpus()
    genesis = replay(nodes, [], T_END, CFG_ON)
    cuts = [T0 + timedelta(days=d) for d in (7, 14, 21)]
    state = replay(nodes, [], cuts[0], CFG_ON)
    for lo, hi in zip(cuts, cuts[1:]):
        snap = json.loads(json.dumps(snapshot(state)))
        state = resume(snap, [n for n in nodes if lo < n.timestamp <= hi], [], hi, CFG_ON,
                       embedding_source=embedding_source_from(nodes))
    assert state.ids == genesis.ids and state.label_of == genesis.label_of
    bs = {(b.a_id, b.b_id): b for b in state.bonds.bonds.values()}
    bg = {(b.a_id, b.b_id): b for b in genesis.bonds.bonds.values()}
    assert set(bs) == set(bg)
    assert all(bs[p].snn == bg[p].snn for p in bs)
    assert max(abs(bs[p].phi - bg[p].phi) for p in bs) <= 1e-12
    assert np.abs(state.heat.h - genesis.heat.h).max() <= 1e-12
