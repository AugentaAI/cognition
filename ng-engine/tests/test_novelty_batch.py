"""The batched novelty gate.

Gating one arrival at a time multiplies the whole active embedding matrix by one vector -- a
memory-bandwidth-bound mat-vec, ~1.5 ms per arrival at 30k nodes. `pipeline.fold_events` gates a
run of consecutive arrivals with one GEMM against the active set the run opened on, plus a small
block among the run's own members, and assembles each arrival's similarities from the two. These
tests pin that against the per-arrival gate it replaces, and pin the batch boundaries that keep a
resumed fold byte-identical to its genesis.

What "the same decisions" means: a GEMM sums each similarity in its own order, so a value can
differ from the mat-vec's in float32's last bit. Two candidates whose similarities tie within that
rounding (~1e-6) can therefore trade places in the nearest-neighbour ORDER -- measured once in
10,000 arrivals on real BGE-M3 claims, with identical neighbour sets. Everything else is equal.
"""
from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import pytest

from cognition.ng_engine import pipeline as P
from cognition.ng_engine.contract import Activation, ExpNode
from cognition.ng_engine.interpret import NoveltyProfile
from cognition.ng_engine.novelty import assess
from cognition.ng_engine.persistence import embedding_source_from, resume, snapshot
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import T0
from ng_engine_corpus import clustered_unit_vectors

CFG = NGConfig(k=4, kmax=10, min_membrane_size=2, consolidate_every_days=1.0,
               bond_half_life_days=1.5, heat_half_life_days=1.0, novelty_tau=0.2)


def _corpus(n=400, seed=3, dup_every=17):
    """Clustered arrivals every 30 min; every `dup_every`-th repeats an earlier vector and text, so
    the run contains real droplets as well as sparks. Recalls every 13 h cut the arrival runs."""
    x = clustered_unit_vectors(n, dim=48, clusters=9, seed=seed)
    nodes = []
    for i in range(n):
        src = i - 5 if i % dup_every == 0 and i >= 5 else i
        nodes.append(ExpNode(f"n{i:04d}", f"claim {src}", T0 + timedelta(minutes=30 * (i + 1)),
                             x[src]))
    acts = [Activation(T0 + timedelta(hours=13 * h, minutes=7), [f"n{4 * h:04d}"], 1.0)
            for h in range(1, n // 26)]
    return nodes, acts


def _gate_log(state):
    return [(e.node_id, e.decision, tuple(e.nearest_ids))
            for e in state.chronicle.entries if isinstance(e, NoveltyProfile)]


@pytest.mark.parametrize("batch", [2, 8, 64])
def test_batched_gate_takes_the_per_arrival_decisions(monkeypatch, batch):
    nodes, acts = _corpus()
    t_end = nodes[-1].timestamp + timedelta(hours=1)
    monkeypatch.setattr(P, "NOVELTY_BATCH", 1)
    one = replay(nodes, acts, t_end, CFG)
    monkeypatch.setattr(P, "NOVELTY_BATCH", batch)
    bat = replay(nodes, acts, t_end, CFG)

    log1, logb = _gate_log(one), _gate_log(bat)
    assert {d for _, d, _ in log1} >= {"founder", "spark", "droplet"}   # the run exercised all three
    assert len(log1) == len(logb)
    for (nid, d1, near1), (_, db, nearb) in zip(log1, logb):
        assert d1 == db, nid
        assert set(near1) == set(nearb), nid
        if near1 != nearb:                                # only a float32 near-tie may reorder
            emb = {n.node_id: np.asarray(n.embedding, float) for n in nodes}
            sims = sorted(abs(emb[a] @ emb[nid] - emb[b] @ emb[nid])
                          for a, b in zip(near1, nearb) if a != b)
            assert sims and sims[0] < 1e-5, nid
    assert bat.ids == one.ids
    assert bat.label_of == one.label_of
    assert set(bat.alias) == set(one.alias)


@pytest.mark.parametrize("batch", [1, 8])
def test_resume_chain_equals_genesis_with_batches_cut_at_checkpoints(monkeypatch, batch):
    """Batches never cross a consolidation and a checkpoint is a consolidation, so a chain of
    resumed folds sees the batches the genesis saw. A small batch puts many boundaries in play;
    batch=1 is the control. Checkpoints sit on cadence instants, anchored at the FIRST event.

    On a dense generic stream like this one the engine's chain agrees with its genesis to
    ROUNDING, not byte for byte (heat ~1e-15, phi ~1e-14
    relative; batch=1 here is that control). So this pins what a batch-boundary misalignment
    would break: identical structure, values to rounding. The byte-for-byte chain, now batched by
    default, is `test_knn_persistence`'s."""
    monkeypatch.setattr(P, "NOVELTY_BATCH", batch)
    nodes, acts = _corpus(n=300, seed=5)
    t0 = nodes[0].timestamp
    cuts = [t0 + timedelta(days=d) for d in (2, 4, 6)]
    genesis = replay(nodes, acts, cuts[-1], CFG)
    window = lambda items, lo, hi: [x for x in items if lo < x.timestamp <= hi]
    state = replay(window(nodes, t0 - timedelta(days=1), cuts[0]),
                   window(acts, t0 - timedelta(days=1), cuts[0]), cuts[0], CFG)
    for lo, hi in zip(cuts, cuts[1:]):
        snap = json.loads(json.dumps(snapshot(state)))
        state = resume(snap, window(nodes, lo, hi), window(acts, lo, hi), hi, CFG, embedding_source=embedding_source_from(nodes))
    last = len(window(nodes, cuts[-2], cuts[-1]))      # a resumed chronicle holds its own window
    assert last and _gate_log(state)[-last:] == _gate_log(genesis)[-last:]
    assert state.ids == genesis.ids
    assert set(state.bonds.bonds) == set(genesis.bonds.bonds)
    assert state.label_of == genesis.label_of and state.alias == genesis.alias
    np.testing.assert_allclose(state.heat.h, genesis.heat.h, rtol=1e-12, atol=1e-15)
    for key, b in genesis.bonds.bonds.items():
        assert state.bonds.bonds[key].phi == pytest.approx(b.phi, rel=1e-12)


def test_a_repeated_id_inside_a_batch_still_fails_loudly(monkeypatch):
    monkeypatch.setattr(P, "NOVELTY_BATCH", 64)
    nodes, _ = _corpus(n=20)
    dup = ExpNode(nodes[3].node_id, "again", nodes[-1].timestamp + timedelta(minutes=5),
                  nodes[4].embedding)
    state = P.NGState(CFG)
    state.t_last = nodes[0].timestamp
    with pytest.raises(ValueError, match="already exists"):
        P.fold_events(state, [(n.timestamp, 0, i, "arrival", n)
                              for i, n in enumerate(nodes + [dup])], P.PassthroughEmbedder())


def test_assess_uses_precomputed_similarities_and_checks_their_length():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((30, 16)).astype(np.float32)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    x = A[7] + 0.05 * rng.standard_normal(16).astype(np.float32)
    x /= np.linalg.norm(x)
    plain = assess(x, A, None, 0.3, k_nearest=4)
    given = assess(x, A, None, 0.3, k_nearest=4, sims=A @ x)
    assert (given.decision, given.nearest_pos, given.novelty) == \
        (plain.decision, plain.nearest_pos, plain.novelty)
    with pytest.raises(ValueError, match="precomputed similarities"):
        assess(x, A, None, 0.3, sims=(A @ x)[:-1])


def test_gate_batch_declines_an_active_set_it_did_not_predict():
    """Defensive: if something other than the batch's own sparks were admitted mid-batch, its
    precomputed rows would be misaligned -- it must hand back None, not wrong numbers."""
    nodes, _ = _corpus(n=12)
    state = replay(nodes[:6], [], nodes[5].timestamp, CFG)
    gate = P._GateBatch(state, nodes[6:], P.PassthroughEmbedder())
    assert gate.sims(state, nodes[6]) is not None
    state.ids.append("intruder")
    assert gate.sims(state, nodes[7]) is None
