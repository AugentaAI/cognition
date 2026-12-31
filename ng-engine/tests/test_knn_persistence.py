"""The persistent kNN buckets through a real fold: incremental refreshes, forgetting,
rebirth, and snapshot/resume.

The engine's standing guarantee is that a chain of resumed folds, checkpointed at cadence
instants, is byte-identical to one genesis replay. With the kNN now carried in the snapshot
rather than recomputed, that holds only if the buckets round-trip losslessly and both paths run
the same incremental updates at the same ticks -- including the compaction a forgetting sweep
triggers and the re-admission a rebirth does. The scenario below forces all three.
"""
from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import pytest

from cognition.ng_engine import instrument
from cognition.ng_engine.contract import Activation, ExpNode
from cognition.ng_engine.persistence import (SCHEMA_VERSION, embedding_source_from, restore,
                                           resume, snapshot)
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import T0

DIM = 32
# compressed clock: daily consolidation, fast bond decay, so an unrecalled topic detaches in days
CFG = NGConfig(k=4, kmax=10, min_membrane_size=2, consolidate_every_days=1.0,
               bond_half_life_days=1.5, heat_half_life_days=1.0,
               preserve_distinct_observations=True)
END = 16


def _near(anchor, rng, spread=0.25):
    v = anchor + spread * rng.standard_normal(DIM)
    return v / np.linalg.norm(v)


def _scenario(with_recalls=True):
    rng = np.random.default_rng(42)
    anchors = np.eye(DIM)[[0, 8, 16]]
    nodes = [ExpNode(f"a{i:02d}", f"topic A claim {i}", T0, _near(anchors[0], rng))
             for i in range(20)]
    nodes += [ExpNode(f"b{i:02d}", f"topic B claim {i}", T0, _near(anchors[1], rng))
              for i in range(20)]
    # a steady stream of new topic-C claims, one every 6h: each daily refresh adds ~4 rows
    nodes += [ExpNode(f"c{i:02d}", f"topic C claim {i}", T0 + timedelta(hours=6 * (i + 1)),
                      _near(anchors[2], rng)) for i in range(4 * (END - 1))]
    if not with_recalls:
        return nodes, []
    acts = [Activation(T0 + timedelta(days=d, hours=1), ["a00", "a01", "a02"], 1.0)
            for d in range(1, END)]
    # topic B is never recalled, decays out, and one of its claims is recalled on day 12
    acts.append(Activation(T0 + timedelta(days=12, hours=2), ["b00"], 1.0))
    return nodes, acts


def _window(items, lo, hi):
    return [x for x in items if lo < x.timestamp <= hi]


def _chain(nodes, acts, cut_days, cfg=CFG):
    cuts = [T0 + timedelta(days=d) for d in cut_days]
    state = replay(nodes, acts, cuts[0], cfg)
    for lo, hi in zip(cuts, cuts[1:]):
        snap = json.loads(json.dumps(snapshot(state)))       # through a real serialization
        state = resume(snap, _window(nodes, lo, hi), _window(acts, lo, hi), hi, cfg,
                       embedding_source=embedding_source_from(nodes))
    return state


@pytest.mark.parametrize("snn_k", [0, 8], ids=["cosine", "shared-neighbour"])
def test_resume_chain_equals_genesis_byte_for_byte_through_forgetting(snn_k):
    """No recalls: every node that stops being refreshed decays out, so each consolidation
    compacts the buckets (rows lose exact entries, some are recomputed) while new claims keep
    arriving (incremental refreshes). Checkpointed at cadence instants, the chain must be
    byte-identical to one genesis replay -- buckets included. With shared-neighbour reweighting
    on the same holds: the factors are read from those buckets, including the
    provisional factor a spark bond takes between consolidations."""
    cfg = NGConfig(**{**CFG.__dict__, "snn_k": snn_k})
    nodes, acts = _scenario(with_recalls=False)
    t_end = T0 + timedelta(days=END)
    with instrument.profile() as prof:
        genesis = replay(nodes, acts, t_end, cfg)
    assert prof.counters.get("knn_refresh_incremental", 0) > 0, "incremental path never ran"
    assert len(genesis.cold.nodes) > 20, "the scenario must forget, so buckets must compact"
    if snn_k:
        assert all(b.snn < 1.0 for b in genesis.bonds.bonds.values()), "the factor never applied"
    state = _chain(nodes, acts, (4, 8, 12, END), cfg)
    assert snapshot(state)["digest"] == snapshot(genesis)["digest"]


def test_resume_chain_through_rebirth_matches_genesis_to_rounding():
    """With recalls a cold node is reborn (re-admitted as a new row). Structure must match
    genesis exactly. Compare numeric values to 1e-12 because heat and plasticity
    can accumulate rounding differences across a resume."""
    nodes, acts = _scenario()
    t_end = T0 + timedelta(days=END)
    genesis = replay(nodes, acts, t_end, CFG)
    reborn = [e for e in genesis.chronicle.entries if getattr(e, "reborn", None)]
    assert reborn, "the scenario must rebirth a cold node"
    state = _chain(nodes, acts, (4, 8, 12, END))

    assert state.ids == genesis.ids
    assert sorted(state.cold.nodes) == sorted(genesis.cold.nodes)
    assert state.label_of == genesis.label_of
    assert np.array_equal(state.knn.idx, genesis.knn.idx)
    assert np.array_equal(state.knn.sim, genesis.knn.sim)
    bs = {(b.a_id, b.b_id): b for b in state.bonds.bonds.values()}
    bg = {(b.a_id, b.b_id): b for b in genesis.bonds.bonds.values()}
    assert set(bs) == set(bg)
    assert max(abs(bs[p].phi - bg[p].phi) for p in bs) <= 1e-12
    assert np.abs(state.heat.h - genesis.heat.h).max() <= 1e-12


def test_incremental_buckets_equal_a_full_recompute_up_to_float32_rounding():
    """Same fold with the kNN recomputed from scratch at every consolidation. The incremental
    refresh multiplies a pair inside a different tile shape than a full build does, so a
    similarity can differ in float32's last bit; nothing structural may differ. Measured on this
    scenario: bond semantic <= 1.8e-7, phi <= 5.4e-9, every set identical."""
    nodes, acts = _scenario()
    t_end = T0 + timedelta(days=END)
    inc = replay(nodes, acts, t_end, CFG)
    full = replay(nodes, acts, t_end, NGConfig(**{**CFG.__dict__, "knn_incremental": False}))

    assert inc.ids == full.ids
    assert sorted(inc.cold.nodes) == sorted(full.cold.nodes)
    assert inc.label_of == full.label_of
    assert ({e.engram_id: sorted(e.member_ids) for e in inc.engrams()}
            == {e.engram_id: sorted(e.member_ids) for e in full.engrams()})
    bi = {(b.a_id, b.b_id): b for b in inc.bonds.bonds.values()}
    bf = {(b.a_id, b.b_id): b for b in full.bonds.bonds.values()}
    assert set(bi) == set(bf)
    assert max(abs(bi[p].semantic - bf[p].semantic) for p in bi) <= 1e-6
    assert max(abs(bi[p].phi - bf[p].phi) for p in bi) <= 1e-6
    idx_inc, _ = inc.knn.neighbours(CFG.k)
    idx_full, _ = full.knn.neighbours(CFG.k)
    assert np.array_equal(idx_inc, idx_full)


def test_snapshot_carries_lossless_buckets():
    nodes, acts = _scenario()
    state = replay(nodes, acts, T0 + timedelta(days=6), CFG)
    snap = snapshot(state)
    assert snap["schema_version"] == SCHEMA_VERSION == 6
    assert len(snap["knn"]["depth"]) == len(snap["ids"])
    again = restore(json.loads(json.dumps(snap)), embedding_source=embedding_source_from(nodes))
    assert np.array_equal(again.knn.idx, state.knn.idx)
    assert np.array_equal(again.knn.sim, state.knn.sim)
    assert np.array_equal(again.knn.depth, state.knn.depth)
    assert snapshot(again)["digest"] == snap["digest"]


def test_restore_refuses_schema_3_and_a_mismatched_bucket_width():
    nodes, acts = _scenario()
    snap = snapshot(replay(nodes, acts, T0 + timedelta(days=3), CFG))
    old = dict(snap, schema_version=3)
    old.pop("digest")
    with pytest.raises(ValueError, match="schema_version"):
        restore(old, embedding_source=embedding_source_from(nodes))
    wider = NGConfig(**{**CFG.__dict__, "knn_slack": CFG.knn_slack + 1})
    with pytest.raises(ValueError, match="bucket width"):
        restore(snap, cfg=wider, embedding_source=embedding_source_from(nodes))
