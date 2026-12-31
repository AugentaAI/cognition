"""The similarity layer runs in float32 (`contract.EMBEDDING_DTYPE`).

The store rounds every embedding through float32 before the engine sees it, so these tests pin
three things: every entry point lands vectors in float32; the float32 decisions agree with a
float64 reference except where the float64 margin is itself below float32 resolution; and the
snapshot round-trips float32 embeddings bit for bit.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from cognition.ng_engine._kernel import weights
from cognition.ng_engine.contract import EMBEDDING_DTYPE, ExpNode
from cognition.ng_engine.novelty import assess
from cognition.ng_engine.persistence import embedding_source_from, restore, snapshot
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import T0, planted_nodes
from ng_engine_corpus import clustered_unit_vectors
from ng_engine_reference_knn import reference_build_weights

K = 5


def test_embedding_dtype_is_float32():
    assert EMBEDDING_DTYPE is np.float32


def test_expnode_stores_float32_unit_vectors_from_float64_input():
    v = np.random.default_rng(0).standard_normal(64)          # float64, not unit
    node = ExpNode(node_id="n", text="t", timestamp=T0, embedding=v)
    assert node.embedding.dtype == EMBEDDING_DTYPE
    assert abs(float(np.linalg.norm(node.embedding.astype(np.float64))) - 1.0) < 1e-6
    np.testing.assert_allclose(node.embedding, v / np.linalg.norm(v), atol=1e-7)


@pytest.mark.parametrize("scale", [1e154, 1e-200])
def test_expnode_normalizes_outside_float32_range_before_rounding(scale):
    """1e154 overflows float32 and 1e-200 underflows it: normalizing in float64 FIRST is what
    keeps the direction."""
    node = ExpNode(node_id="n", text="t", timestamp=T0, embedding=[scale, scale, 0.0])
    assert node.embedding.dtype == EMBEDDING_DTYPE
    np.testing.assert_allclose(node.embedding, [2 ** -0.5, 2 ** -0.5, 0.0], atol=1e-7)


class _Float64Embedder:
    """A model-backed embedder shape: returns an unnormalized-then-normalized float64 vector."""

    def resolve(self, node):
        rng = np.random.default_rng(int(node.node_id[1:]))     # stable, unlike hash()
        v = rng.standard_normal(16)
        return v / np.linalg.norm(v)


def test_an_embedder_that_returns_float64_still_lands_float32_everywhere():
    nodes = [ExpNode(node_id=f"n{i}", text=f"text {i}", timestamp=T0 + timedelta(hours=i))
             for i in range(12)]
    state = replay(nodes, [], T0 + timedelta(days=1), NGConfig(), embedder=_Float64Embedder())
    assert state.emb.dtype == EMBEDDING_DTYPE
    for nid in state.ids:
        assert state.nodes[nid].embedding.dtype == EMBEDDING_DTYPE
    # the row in the matrix IS the node's vector, bit for bit
    for p, nid in enumerate(state.ids):
        assert np.array_equal(state.emb[p], state.nodes[nid].embedding)


def test_snapshot_round_trip_is_bit_exact_for_float32_embeddings():
    """Schema 5 carries no vectors: a restore hydrates them from the node source, and the
    hydrated rows are the admitted float32 vectors bit for bit."""
    nodes, _ = planted_nodes(n_membranes=3, per_membrane=10, arrival_gap_hours=6.0)
    state = replay(nodes, [], T0 + timedelta(days=14), NGConfig())
    snap = snapshot(state)
    assert all("embedding" not in nd for nd in snap["nodes"].values())
    again = restore(snap, embedding_source=embedding_source_from(nodes))
    assert again.emb.dtype == EMBEDDING_DTYPE
    assert np.array_equal(again.emb, state.emb)
    for nid in state.ids:
        assert np.array_equal(again.nodes[nid].embedding, state.nodes[nid].embedding)
    assert snapshot(again)["digest"] == snap["digest"]


def test_novelty_decisions_match_a_float64_reference_away_from_tau():
    """Seeded property loop: the float32 gate and a float64 reference make the same droplet/spark
    call and pick the same nearest node, unless the float64 margin is below 1e-6."""
    rng = np.random.default_rng(3)
    tau = 0.35
    active = clustered_unit_vectors(400, dim=64, seed=5)
    checked = 0
    for trial in range(300):
        cand = clustered_unit_vectors(1, dim=64, seed=1000 + trial)[0]
        if trial % 3 == 0:                          # near-duplicates exercise the droplet side
            cand = active[rng.integers(len(active))] + 0.05 * rng.standard_normal(64)
            cand = (cand / np.linalg.norm(cand)).astype(np.float32).astype(np.float64)
        sims64 = active @ cand
        nu64 = 1.0 - float(np.clip(sims64.max(), -1.0, 1.0))
        a = assess(cand, active, None, tau=tau)
        assert abs(a.novelty - nu64) <= 1e-6
        if abs(nu64 - tau) >= 1e-6:
            assert a.decision == ("droplet" if nu64 < tau else "spark")
            checked += 1
        top2 = np.sort(sims64)[-2:]
        if top2[1] - top2[0] >= 1e-6:
            assert a.nearest_pos[0] == int(np.argmax(sims64))
    assert checked >= 290


def _neighbour_sets(w):
    w = w.tocsr()
    return [set(w.indices[w.indptr[i]:w.indptr[i + 1]]) for i in range(w.shape[0])]


def test_float32_knn_graph_matches_the_float64_reference_except_near_ties():
    x = clustered_unit_vectors(2000, dim=128, seed=11)
    w32 = weights.build_weights(x, k=K, kernel="cosine")
    w64 = reference_build_weights(x, k=K, kernel="cosine")

    # rows whose 5th/6th neighbour similarities are closer than float32 can resolve
    g = x @ x.T
    np.fill_diagonal(g, -np.inf)
    top = np.sort(np.partition(g, -(K + 1), axis=1)[:, -(K + 1):], axis=1)
    tie_rows = set(np.flatnonzero(top[:, 1] - top[:, 0] < 1e-5))

    s32, s64 = _neighbour_sets(w32), _neighbour_sets(w64)
    differing = {i for i in range(len(s32)) if s32[i] != s64[i]}
    tie_or_neighbour_of_tie = set(tie_rows)
    for i in tie_rows:                               # symmetrization spreads a tie to its partner
        tie_or_neighbour_of_tie |= s64[i] | s32[i]
    assert differing <= tie_or_neighbour_of_tie

    common = w32.multiply(w64 != 0)
    diff = abs(common - w64.multiply(w32 != 0))
    assert diff.max() <= 2e-6
    assert abs(w32 - w32.T).max() == 0.0 and w32.diagonal().max() == 0.0 and w32.min() >= 0.0
