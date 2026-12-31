"""Tests for cognition/ng_engine/membrane.py — membrane formation over the effective bond graph.

Membranes are the metastable regions of the effective bond graph; permeability is low for a
strong wall. Everything here is deterministic (fixed seeds, explicit timestamps, synthetic
planted data from cognition.ng_engine.synthetic) — no network, no models, no wall clock.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine import membrane as mem
from cognition.ng_engine.contract import ExpNode
from cognition.ng_engine.membrane import (
    PERM_EPS,
    MembraneSet,
    form_membranes,
    membrane_profiles,
    membrane_strength,
)
from cognition.ng_engine.synthetic import T0, membrane_centers, planted_nodes

# ---------------------------------------------------------------------------
# helpers (self-contained; no conftest dependencies)
# ---------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def knn_cosine_graph(nodes, k: int = 5) -> tuple[sp.csr_matrix, list]:
    """Symmetric k-NN cosine adjacency over ExpNode embeddings.

    Weights are max(0, cosine); symmetrization is union-with-max; zero diagonal.
    Deterministic given the node embeddings (pure numpy argsort — no sklearn).
    """
    ids = [n.node_id for n in nodes]
    X = np.stack([n.embedding for n in nodes])
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    n = len(ids)
    rows, cols, vals = [], [], []
    for i in range(n):
        for j in np.argsort(-S[i], kind="stable")[:k]:
            w = float(max(0.0, S[i, j]))
            if w > 0.0:
                rows.append(i)
                cols.append(int(j))
                vals.append(w)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    return A.maximum(A.T).tocsr(), ids


def bridge_node(dim: int, k_a: int, k_b: int, node_id: str, seed: int) -> ExpNode:
    """An exp-node halfway between planted centers k_a and k_b (a membrane bridge)."""
    rng = np.random.default_rng(seed)
    centers = membrane_centers(max(k_a, k_b) + 1, dim)
    vec = _unit(centers[k_a] + centers[k_b] + 0.05 * rng.standard_normal(dim))
    return ExpNode(node_id=node_id, text=f"bridge between membranes {k_a} and {k_b}",
                   timestamp=T0, embedding=vec, metadata={"bridge": (k_a, k_b)})


def bridged_scenario():
    """3 planted blocks; blocks 1 and 2 joined by two bridge nodes; block 0 sealed.

    Orthogonal centers + clamped-cosine weights guarantee block 0 is a separate
    connected component (between-block cosine ~ 0 is clamped away), so its
    membrane has an empty cut-set (cut weight 0), i.e. permeability exactly 0 — the sealed ground truth.
    """
    nodes, gt = planted_nodes(n_membranes=3, per_membrane=8, dim=24,
                              spread=0.10, seed=7)
    bridges = [bridge_node(24, 1, 2, "bridge0", seed=101),
               bridge_node(24, 1, 2, "bridge1", seed=102)]
    W, ids = knn_cosine_graph(nodes + bridges, k=5)
    return W, ids, gt, [b.node_id for b in bridges]


def membrane_of_block(mset: MembraneSet, gt: dict, block: int):
    """The membrane holding the majority of planted block `block`'s nodes."""
    best, best_count = None, -1
    for mb in mset.membranes:
        c = sum(1 for nid in mb.member_ids if gt.get(nid) == block)
        if c > best_count:
            best, best_count = mb, c
    return best


# ---------------------------------------------------------------------------
# PLANTED RECOVERY
# ---------------------------------------------------------------------------


def test_planted_recovery_three_blocks():
    """form_membranes(m_override=3) on 3 well-separated planted blocks recovers the
    planted partition up to label permutation with at most one misassigned node."""
    nodes, gt = planted_nodes(n_membranes=3, per_membrane=8, dim=24,
                              spread=0.12, seed=11)
    W, ids = knn_cosine_graph(nodes, k=5)
    mset = form_membranes(W, ids, m_override=3)

    assert len(mset.membranes) == 3
    assert set(np.unique(mset.labels)) <= {0, 1, 2}

    truth = np.array([gt[i] for i in ids])
    best_agree = max(
        int(np.sum(np.array([perm[l] for l in mset.labels]) == truth))
        for perm in itertools.permutations(range(3))
    )
    assert best_agree >= len(ids) - 1, (
        f"planted partition not recovered: only {best_agree}/{len(ids)} agree")


# ---------------------------------------------------------------------------
# PERMEABILITY ORDERING
# ---------------------------------------------------------------------------


def test_permeability_sealed_below_bridged():
    """Membranes sharing bridge nodes leak (cut > 0 ⇒ permeability > 0); a sealed
    block (its own connected component) has permeability 0 — strictly lower."""
    W, ids, gt, _ = bridged_scenario()
    mset = form_membranes(W, ids, m_override=3)
    assert len(mset.membranes) == 3

    sealed = membrane_of_block(mset, gt, 0)
    bridged_1 = membrane_of_block(mset, gt, 1)
    bridged_2 = membrane_of_block(mset, gt, 2)
    assert sealed is not bridged_1 and sealed is not bridged_2

    assert sealed.permeability == pytest.approx(0.0, abs=1e-12)
    assert bridged_1.permeability > sealed.permeability
    assert bridged_2.permeability > sealed.permeability


# ---------------------------------------------------------------------------
# SOFT MEMBERSHIP
# ---------------------------------------------------------------------------


def test_soft_membership_bounds_core_and_bridges():
    """All chi values lie in [0,1]; each membrane's core_id is its argmax-chi
    member; bridge_ids are exactly the members with chi < 0.7."""
    W, ids, gt, bridge_ids = bridged_scenario()
    mset = form_membranes(W, ids, m_override=3)

    assert mset.chi is not None
    assert np.all(mset.chi >= 0.0) and np.all(mset.chi <= 1.0)

    for mb in mset.membranes:
        # memberships dict mirrors chi and stays in [0, 1]
        assert set(mb.memberships) == set(mb.member_ids)
        for v in mb.memberships.values():
            assert 0.0 <= v <= 1.0
        # core is the argmax-chi member of THIS membrane
        assert mb.core_id in mb.member_ids
        assert mb.memberships[mb.core_id] == pytest.approx(max(mb.memberships.values()))
        # bridge_ids <=> chi < 0.7, and bridges are members
        expected_bridges = {nid for nid, v in mb.memberships.items() if v < 0.7}
        assert set(mb.bridge_ids) == expected_bridges
        for b in mb.bridge_ids:
            assert mb.memberships[b] < 0.7

    # the planted 50/50 mixers must be flagged as bridges of whichever membrane
    # absorbed them (their soft membership cannot be near-certain)
    for bid in bridge_ids:
        home = next(mb for mb in mset.membranes if bid in mb.member_ids)
        assert bid in home.bridge_ids, f"planted mixer {bid} not flagged as bridge"


# ---------------------------------------------------------------------------
# LABELS: isolated nodes, degenerate sizes, eigensolver guard
# ---------------------------------------------------------------------------


def test_isolated_nodes_labelled_minus_one_and_unmembraned():
    """Degree-0 nodes take label -1 and appear in no membrane's member list."""
    nodes, _ = planted_nodes(n_membranes=2, per_membrane=6, dim=16,
                             spread=0.10, seed=3)
    W, ids = knn_cosine_graph(nodes, k=4)
    # append an isolated node: extend W by an all-zero row/column
    n = W.shape[0]
    W_ext = sp.lil_matrix((n + 1, n + 1), dtype=np.float64)
    W_ext[:n, :n] = W
    ids_ext = ids + ["loner"]

    mset = form_membranes(W_ext.tocsr(), ids_ext, m_override=2)
    assert mset.label_of("loner") == -1
    assert mset.labels[-1] == -1
    for mb in mset.membranes:
        assert "loner" not in mb.member_ids
    # bonded nodes all got real labels
    assert np.all(mset.labels[:-1] >= 0)


def test_degenerate_inputs_skip_eigensolver(monkeypatch):
    """n=0, n=1, and n_bonded<2 all return an empty membrane list WITHOUT ever
    calling the eigensolver (guarded before any spectral work)."""
    def _boom(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("eigensolver must not be touched for degenerate inputs")

    monkeypatch.setattr(mem._v2spec, "smallest_eigpairs", _boom)

    # n = 0
    mset0 = form_membranes(sp.csr_matrix((0, 0)), [], m_override=3)
    assert mset0.membranes == [] and mset0.labels.shape == (0,)
    assert mset0.eigenvalues.shape == (0,)

    # n = 1
    mset1 = form_membranes(sp.csr_matrix((1, 1)), ["only"], m_override=3)
    assert mset1.membranes == []
    assert list(mset1.labels) == [-1]
    assert mset1.label_of("only") == -1

    # n = 3 but zero bonds anywhere (n_bonded = 0 < 2)
    mset3 = form_membranes(sp.csr_matrix((3, 3)), ["a", "b", "c"], m_override=2)
    assert mset3.membranes == []
    assert list(mset3.labels) == [-1, -1, -1]


def test_label_of_unknown_id_is_minus_one():
    """MembraneSet.label_of on an id absent from `ids` returns -1, not an error."""
    nodes, _ = planted_nodes(n_membranes=1, per_membrane=5, dim=8,
                             spread=0.10, seed=2)
    W, ids = knn_cosine_graph(nodes, k=3)
    mset = form_membranes(W, ids, m_override=1)
    assert mset.label_of("no-such-node") == -1


# ---------------------------------------------------------------------------
# membrane_strength
# ---------------------------------------------------------------------------


def test_membrane_strength_monotone_and_finite_at_zero_permeability():
    """Strength is strictly increasing in size (fixed permeability), strictly
    decreasing in permeability (fixed size), and finite at permeability 0
    thanks to the PERM_EPS floor: strength(0, s) = log1p(s)/PERM_EPS."""
    # increasing in size
    for size_lo, size_hi in [(1, 2), (5, 10), (10, 100)]:
        assert membrane_strength(0.3, size_hi) > membrane_strength(0.3, size_lo)
    # decreasing in permeability
    for p_lo, p_hi in [(0.0, 0.1), (0.1, 0.4), (0.4, 1.0)]:
        assert membrane_strength(p_lo, 12) > membrane_strength(p_hi, 12)
    # finite (and exactly the floor formula) at a perfectly sealed membrane
    s0 = membrane_strength(0.0, 8)
    assert np.isfinite(s0)
    assert s0 == pytest.approx(np.log1p(8) / PERM_EPS)
    # empty membrane has zero strength; negative permeability is clamped
    assert membrane_strength(0.5, 0) == 0.0
    assert membrane_strength(-0.2, 8) == membrane_strength(0.0, 8)


def test_membrane_dataclass_derives_size_and_strength():
    """Membrane.__post_init__ derives size from member_ids and strength from the
    (permeability, size) formula — the stored fields cannot disagree."""
    mb = mem.Membrane(index=0, member_ids=["a", "b", "c"],
                      memberships={"a": 0.9, "b": 0.8, "c": 0.5},
                      permeability=0.2, core_id="a")
    assert mb.size == 3
    assert mb.strength == pytest.approx(membrane_strength(0.2, 3))


# ---------------------------------------------------------------------------
# auto selection path
# ---------------------------------------------------------------------------


def test_auto_selection_on_connected_planted_graph():
    """m_override=None (eigengap auto-selection) runs without error on a connected
    planted graph and yields at least one membrane covering every bonded node."""
    nodes, _ = planted_nodes(n_membranes=1, per_membrane=12, dim=16,
                             spread=0.12, seed=17)
    W, ids = knn_cosine_graph(nodes, k=5)
    # a k-NN graph over one tight planted cluster is connected
    n_comp, _ = sp.csgraph.connected_components(W, directed=False)
    assert n_comp == 1

    mset = form_membranes(W, ids, m_override=None)
    assert len(mset.membranes) >= 1
    assert np.all(mset.labels >= 0)                       # everyone membraned
    covered = {nid for mb in mset.membranes for nid in mb.member_ids}
    assert covered == set(ids)


def test_auto_selection_finds_two_blocks_across_weak_bridge():
    """Auto-selection on two planted blocks joined by one weak edge (connected
    graph, deep spectral gap at m=2) recovers exactly two membranes."""
    nodes, gt = planted_nodes(n_membranes=2, per_membrane=8, dim=16,
                              spread=0.10, seed=5)
    W, ids = knn_cosine_graph(nodes, k=4)
    W = W.tolil()
    i, j = ids.index("m0n00"), ids.index("m1n00")
    W[i, j] = W[j, i] = 0.05                              # one weak inter-block bond
    W = W.tocsr()
    n_comp, _ = sp.csgraph.connected_components(W, directed=False)
    assert n_comp == 1

    mset = form_membranes(W, ids, m_override=None)
    assert len(mset.membranes) == 2
    truth = np.array([gt[i] for i in ids])
    best = max(
        int(np.sum(np.array([perm[l] for l in mset.labels]) == truth))
        for perm in itertools.permutations(range(2))
    )
    assert best == len(ids)


# ---------------------------------------------------------------------------
# DETERMINISM
# ---------------------------------------------------------------------------


def test_determinism_identical_calls_identical_results():
    """Two identical form_membranes calls yield identical labels, identical member
    lists, identical permeabilities, and identical soft-membership matrices."""
    W, ids, _, _ = bridged_scenario()
    a = form_membranes(W, ids, m_override=3)
    b = form_membranes(W, ids, m_override=3)

    assert np.array_equal(a.labels, b.labels)
    assert np.array_equal(a.eigenvalues, b.eigenvalues)
    assert np.array_equal(a.chi, b.chi)
    assert len(a.membranes) == len(b.membranes)
    for ma, mb in zip(a.membranes, b.membranes):
        assert ma.index == mb.index
        assert ma.member_ids == mb.member_ids
        assert ma.bridge_ids == mb.bridge_ids
        assert ma.core_id == mb.core_id
        assert ma.permeability == mb.permeability
        assert ma.strength == mb.strength


# ---------------------------------------------------------------------------
# membrane_profiles
# ---------------------------------------------------------------------------


def test_membrane_profiles_render_and_wire_fields_through():
    """membrane_profiles renders one MembraneProfile per membrane; describe()
    mentions permeability; heat / retention / engram / class-mix inputs are wired
    through to the matching membrane index (missing ones default cleanly)."""
    W, ids, _, _ = bridged_scenario()
    mset = form_membranes(W, ids, m_override=3)
    idx0 = mset.membranes[0].index

    heat = {idx0: 1.5}
    retention = {idx0: 0.83}
    engrams = {idx0: "engram-000"}
    classes = {nid: ("episodic" if nid.startswith("m0") else "semantic")
               for nid in ids}

    profiles = membrane_profiles(mset, t_str="2026-01-05T00:00:00Z",
                                 heat_by_membrane=heat,
                                 retention_by_membrane=retention,
                                 engram_of_membrane=engrams,
                                 class_of_node=classes)
    assert len(profiles) == len(mset.membranes)

    by_idx = {p.membrane_index: p for p in profiles}
    for mbr in mset.membranes:
        p = by_idx[mbr.index]
        assert p.t == "2026-01-05T00:00:00Z"
        assert p.member_ids == mbr.member_ids
        assert p.core_id == mbr.core_id
        assert p.bridge_ids == mbr.bridge_ids
        assert p.permeability == pytest.approx(mbr.permeability, abs=1e-4)
        assert p.strength == pytest.approx(mbr.strength, abs=1e-3)
        assert sum(p.class_mix.values()) == len(mbr.member_ids)
        text = p.describe()
        assert "permeability" in text
        assert f"#{mbr.index}" in text

    # wired-through fields land on the right membrane, defaults elsewhere
    assert by_idx[idx0].heat == pytest.approx(1.5)
    assert by_idx[idx0].retention == pytest.approx(0.83)
    assert by_idx[idx0].engram_id == "engram-000"
    assert "engram-000" in by_idx[idx0].describe()
    assert "retains 83%" in by_idx[idx0].describe()
    for mbr in mset.membranes:
        if mbr.index == idx0:
            continue
        assert by_idx[mbr.index].heat == 0.0
        assert by_idx[mbr.index].retention is None
        assert by_idx[mbr.index].engram_id is None


def test_membrane_profiles_without_optional_inputs():
    """membrane_profiles with all optional maps omitted still renders: heat 0,
    retention None, empty class mix — and describe() stays readable."""
    nodes, _ = planted_nodes(n_membranes=2, per_membrane=6, dim=16,
                             spread=0.10, seed=13)
    W, ids = knn_cosine_graph(nodes, k=4)
    mset = form_membranes(W, ids, m_override=2)
    profiles = membrane_profiles(mset, t_str="2026-02-01T00:00:00Z")
    assert len(profiles) == 2
    for p in profiles:
        assert p.heat == 0.0
        assert p.retention is None
        assert p.engram_id is None
        assert p.class_mix == {}
        assert "permeability" in p.describe()
