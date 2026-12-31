"""Flattening a `MembraneTree` back into the flat `MembraneSet` every consumer already reads.

The tree is the interesting object; the adapter is where it can quietly go wrong. Two numbers mean
something DIFFERENT inside a tree than outside it, and both feed engram strength and lineage:

  * a leaf's permeability was measured by its parent on the INDUCED subgraph — blind to every edge
    leaving the parent, so carrying it up understates the cut weight and inflates strength;
  * a leaf's soft chi is relative to its siblings only, so a depth-3 value is not comparable to a
    depth-1 one.

So most of these tests are not "does it produce membranes" but "does each field still mean what its
consumer thinks it means". The load-bearing one is `test_labels_and_member_ids_agree...`: the heat
field keys by label and the ledger looks heat up by `Membrane.index`, so a labelling that disagrees
with the membrane objects silently misattributes heat to the wrong engram.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine._kernel import membrane_topology as _topology
from cognition.ng_engine.engram import EngramLedger
from cognition.ng_engine.membrane import (Membrane, MembraneSet, MembraneTree,
                                          flatten_membrane_tree, form_membranes,
                                          form_membranes_recursive, form_membranes_recursive_flat)


def T(day: int) -> datetime:
    return datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=day)


def _block_graph(sizes, within, between, seed=0):
    """A weighted graph with planted blocks: `within` inside a block, `between` across."""
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    lab = np.concatenate([np.full(s, i) for i, s in enumerate(sizes)])
    W = np.where(lab[:, None] == lab[None, :], within, between).astype(float)
    W += rng.normal(0, 1e-6, (n, n))
    W = np.abs((W + W.T) / 2)
    np.fill_diagonal(W, 0.0)
    return sp.csr_matrix(W), [f"n{i}" for i in range(n)], lab


def _hierarchical_graph(groups, subs, size, seed=0):
    """`groups` super-clusters, each split into `subs` sub-clusters. Three weight tiers, so a
    recursive partitioner should recover two levels."""
    rng = np.random.default_rng(seed)
    n = groups * subs * size
    g = np.repeat(np.arange(groups), subs * size)
    s = np.repeat(np.arange(groups * subs), size)
    W = np.full((n, n), 0.02)
    W[g[:, None] == g[None, :]] = 0.35
    W[s[:, None] == s[None, :]] = 0.95
    W += rng.normal(0, 1e-6, (n, n))
    W = np.abs((W + W.T) / 2)
    np.fill_diagonal(W, 0.0)
    return sp.csr_matrix(W), [f"n{i}" for i in range(n)], g, s


def _components_graph(sizes=(8, 8, 3), within=1.0, dust_to_first=0.0):
    """Blocks separated by EXACT zeros (no noise floor), so `auto_num_membranes` returns exactly
    len(sizes) by its documented component contract and a below-floor block is dropped for the
    reason a test intends — not because the partitioner read a borderline gap differently.

    Symmetry is broken deterministically WITHIN blocks only, so the between-block zeros stay exact
    and an unreattachable id really has zero affinity everywhere.

    `dust_to_first` weakly wires the last (below-floor) block to the first one, which is how a
    reattachment target is planted: it must dominate nothing but zero.
    """
    n = sum(sizes)
    lab = np.concatenate([np.full(s, i) for i, s in enumerate(sizes)])
    last = len(sizes) - 1
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if lab[i] == lab[j]:
                W[i, j] = W[j, i] = within - 1e-6 * ((i * 7 + j) % 5)
            elif dust_to_first and {lab[i], lab[j]} == {0, last}:
                W[i, j] = W[j, i] = dust_to_first
    ids = [f"n{i}" for i in range(n)]
    return sp.csr_matrix(W), ids, lab


def _uneven_block_graph(sizes, withins, between, seed=1):
    """Blocks with DIFFERENT internal cohesion, so PCCA+ returns chi of visibly different sharpness
    per block. `_block_graph`'s single `within` cannot express that, and the sharpness gap is the
    whole point of the fixture below."""
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    lab = np.concatenate([np.full(s, i) for i, s in enumerate(sizes)])
    W = np.full((n, n), float(between))
    for b, w in enumerate(withins):
        W[(lab[:, None] == b) & (lab[None, :] == b)] = w
    W += rng.normal(0, 1e-3, (n, n))
    W = np.abs((W + W.T) / 2)
    np.fill_diagonal(W, 0.0)
    return sp.csr_matrix(W), [f"n{i:02d}" for i in range(n)], lab


def _reference_permeability(W, mset: MembraneSet, s: int) -> float:
    """phi(S) recomputed from scratch over the whole bonded graph — the number the adapter must
    produce, derived independently of it."""
    Wc = sp.csr_matrix(W).astype(np.float64)
    deg = np.asarray(Wc.sum(axis=1)).ravel()
    bidx = np.flatnonzero(deg > 0)
    sub = Wc[np.ix_(bidx, bidx)].tocsr()
    return float(_topology.permeability(sub, mset.labels[bidx], s))


def _parent_local_membrane(tree: MembraneTree, member_ids):
    """The `Membrane` a parent split produced for this member set — the object whose permeability
    was measured on the induced subgraph, i.e. the number the adapter must NOT carry up."""
    want = frozenset(member_ids)
    for node in tree.walk():
        if node.mset is None:
            continue
        for mb in node.mset.membranes:
            if frozenset(mb.member_ids) == want:
                return mb
    return None


# --------------------------------------------------------------- the labels <-> membranes contract

def test_labels_and_member_ids_agree_for_every_membrane():
    """THE load-bearing invariant. `state.label_of` comes from `mset.labels`, `heat_by_membrane`
    keys by that label, and `reconcile` looks heat up by `Membrane.index` — so if the labelling and
    the membrane objects disagree, heat is attributed to the wrong engram and nothing raises."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    mset, _tree = form_membranes_recursive_flat(W, ids)

    assert mset.ids == ids, "labels are positional: they must stay aligned to the input ids"
    assert mset.labels.shape == (len(ids),)
    assert [mb.index for mb in mset.membranes] == list(range(len(mset.membranes)))
    for mb in mset.membranes:
        by_label = {ids[p] for p in np.flatnonzero(mset.labels == mb.index)}
        assert by_label == set(mb.member_ids), f"membrane {mb.index} disagrees with the labelling"
        assert mb.size == len(mb.member_ids)
        assert mset.label_of(mb.core_id) == mb.index
    # no id in two membranes
    everywhere = [nid for mb in mset.membranes for nid in mb.member_ids]
    assert len(everywhere) == len(set(everywhere))


def test_leaves_become_membranes_and_cover_the_placed_population():
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    mset, tree = form_membranes_recursive_flat(W, ids, reattach_dropped=False)
    populated = [lf for lf in tree.leaves() if lf.member_ids]
    assert len(mset.membranes) == len(populated)
    assert {nid for mb in mset.membranes for nid in mb.member_ids} == set(tree.leaf_of())


# --------------------------------------------------------------------------- (a) permeability

def test_permeability_is_measured_against_the_whole_graph():
    """Every membrane's phi must equal a from-scratch full-graph computation. This is the property
    that keeps engram strength honest: `membrane_strength` is 1/(phi+eps)*log1p(size)."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    mset, _tree = form_membranes_recursive_flat(W, ids)
    assert mset.membranes
    for mb in mset.membranes:
        assert mb.permeability == pytest.approx(_reference_permeability(W, mset, mb.index))
        assert mb.permeability >= 0.0


def test_permeability_is_not_the_parent_local_number_it_would_have_inherited():
    """The distinction has to be real, not cosmetic: for a leaf below the root, the phi its parent
    measured on the induced subgraph is a different number from the one the flat set reports, and
    the flat one is the one that describes the whole graph."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    # reattachment off, so membranes correspond 1:1 and in order to the populated leaves and each
    # can be compared against the exact `Membrane` its parent produced for the same member set
    mset, tree = form_membranes_recursive_flat(W, ids, reattach_dropped=False)
    populated = [lf for lf in tree.leaves() if lf.member_ids]
    assert len(populated) == len(mset.membranes)

    differed = 0
    for leaf, mb in zip(populated, mset.membranes):
        if leaf.depth < 1:
            continue
        local = _parent_local_membrane(tree, mb.member_ids)
        assert local is not None, f"{leaf.path} should be traceable to its parent's split"
        if local.permeability != pytest.approx(mb.permeability):
            differed += 1
            # the induced-subgraph view cannot see edges leaving the parent, so the inherited
            # number is the optimistic one; strength must move with the corrected phi
            assert mb.strength != pytest.approx(local.strength)
    assert differed, "no leaf's phi changed — the adapter is carrying the parent-local number up"


# ------------------------------------------------------- the flat fold is the degenerate case

def test_a_root_that_never_split_flattens_to_the_flat_fold():
    """A tree with one leaf is a flat fold with extra steps, and must be byte-comparable to one —
    otherwise 'purely additive' is not true at the bottom of the recursion."""
    W, ids, _ = _block_graph([40], within=0.6, between=0.6)
    tree = form_membranes_recursive(W, ids)
    assert tree.root.is_leaf, "fixture must not split"

    flat = form_membranes(W, ids)
    flattened = flatten_membrane_tree(tree, W, ids)
    assert np.array_equal(flattened.labels, flat.labels)
    assert [sorted(m.member_ids) for m in flattened.membranes] == \
           [sorted(m.member_ids) for m in flat.membranes]
    assert [m.core_id for m in flattened.membranes] == [m.core_id for m in flat.membranes]
    for a, b in zip(flattened.membranes, flat.membranes):
        assert a.permeability == pytest.approx(b.permeability)
        assert a.memberships == pytest.approx(b.memberships)


def test_unbonded_ids_are_unmembraned_and_appear_in_no_membrane():
    """A leaf keeps every member it was given, including ids with no surviving bond. The flat
    fold's convention is label -1 for those, and the forgetting sweep — not an engram — is what
    handles them."""
    W, ids, _ = _block_graph([12, 12], within=0.9, between=0.02)
    n = W.shape[0]
    big = sp.lil_matrix((n + 3, n + 3))
    big[:n, :n] = W
    ids_ext = ids + ["iso0", "iso1", "iso2"]           # three ids with no bond at all
    W_ext = big.tocsr()

    mset, tree = form_membranes_recursive_flat(W_ext, ids_ext)
    assert set(tree.root.member_ids) >= {"iso0", "iso1", "iso2"}, "the tree does carry them"
    for iso in ("iso0", "iso1", "iso2"):
        assert mset.label_of(iso) == -1
        assert all(iso not in mb.member_ids for mb in mset.membranes)


# ------------------------------------------------------------------------- (b) reattachment

def test_dropped_ids_are_reattached_by_strongest_bond_affinity():
    """The floor drops BONDED ids a flat fold would have placed. Left at -1 they are in no engram
    and exposed to the forgetting sweep, which silently shrinks the retrieval pool — so by default
    each rejoins the leaf it has the most effective bond weight into."""
    W, ids, lab = _components_graph((8, 8, 3), dust_to_first=0.05)
    dust = {ids[i] for i in range(len(ids)) if lab[i] == 2}
    block0 = {ids[i] for i in range(len(ids)) if lab[i] == 0}

    tree = form_membranes_recursive(W, ids, min_cluster=4, max_depth=1)
    assert set(tree.dropped_ids()) == dust, "fixture must actually drop the below-floor block"

    off = flatten_membrane_tree(tree, W, ids, reattach_dropped=False)
    for nid in dust:
        assert off.label_of(nid) == -1

    on = flatten_membrane_tree(tree, W, ids, reattach_dropped=True)
    home = {mb.index for mb in on.membranes if set(mb.member_ids) & block0}
    assert len(home) == 1
    for nid in dust:
        assert on.label_of(nid) in home, "dust is wired only to block 0; it must land there"

    # the placement is an argmax over affinity, verifiable without the adapter
    for nid in dust:
        row = sp.csr_matrix(W).getrow(ids.index(nid)).toarray().ravel()
        tot = {}
        for j, w in enumerate(row):
            lab_j = int(off.labels[j])                 # the PRE-reattachment labelling
            if w > 0 and lab_j >= 0:
                tot[lab_j] = tot.get(lab_j, 0.0) + float(w)
        assert on.label_of(nid) == max(sorted(tot), key=lambda k: tot[k])


def test_an_id_with_no_affinity_anywhere_stays_unmembraned():
    """Reattachment must not invent a home. A dropped block with EXACT zeros to everything has no
    argmax to take, and guessing one would fabricate a member of an engram."""
    W, ids, lab = _components_graph((8, 8, 3), dust_to_first=0.0)
    dust = {ids[i] for i in range(len(ids)) if lab[i] == 2}
    tree = form_membranes_recursive(W, ids, min_cluster=4, max_depth=1)
    assert set(tree.dropped_ids()) == dust

    mset = flatten_membrane_tree(tree, W, ids, reattach_dropped=True)
    for nid in dust:
        assert mset.label_of(nid) == -1
        assert all(nid not in mb.member_ids for mb in mset.membranes)


# --------------------------------------------------------- (c) memberships, bridges, the core

def test_memberships_come_from_the_split_that_created_the_leaf():
    """Parent-local by design, and therefore exactly the parent's numbers — not a rescaled or
    recomputed variant that would look comparable across depths without being so."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    mset, tree = form_membranes_recursive_flat(W, ids, reattach_dropped=False)
    checked = 0
    for mb in mset.membranes:
        local = _parent_local_membrane(tree, mb.member_ids)
        if local is None:
            continue
        checked += 1
        assert mb.memberships == pytest.approx(local.memberships)
    assert checked, "no membrane could be traced to the split that made it"


def test_a_leaf_whose_own_partition_was_rejected_reads_ONE_membrane_of_chi():
    """A leaf that read a spectrum and kept every member can still hold a MULTI-membrane mset:
    `only N part(s) of >= min_cluster` rejects the partition without dropping anybody. Taking the
    union of those membranes' chi would mix values measured against different reference membranes
    into one map, and `core_id` is an argmax over that map — so the below-floor block, which is
    crisp (chi -> 1.0) exactly because it was too small and too separated to keep, out-scores the
    main body and captures the anchor for the summary medoid and the heat-retention probe.

    Measured on this fixture before the dominant-membrane rule: `core_id` was `n12`, a member of
    the 3-node block the floor had just rejected, anchoring a 15-member membrane.
    """
    W, ids, lab = _uneven_block_graph([12, 3], withins=[0.25, 0.99], between=0.18, seed=1)
    tree = form_membranes_recursive(W, ids, min_cluster=4)
    root = tree.root
    # the fixture has to actually reach the branch under test, or this asserts nothing
    assert root.is_leaf and root.mset is not None
    assert root.stop_reason and root.stop_reason.startswith("only 1 part(s)")
    assert len(root.mset.membranes) == 2, "the rejected partition must leave two membranes behind"

    dominant = max(root.mset.membranes, key=lambda mb: len(mb.member_ids))
    rejected = {nid for mb in root.mset.membranes if mb is not dominant for nid in mb.member_ids}
    assert len(rejected) == 3

    mset = flatten_membrane_tree(tree, W, ids)
    assert len(mset.membranes) == 1, "the leaf keeps every member, so it flattens to one membrane"
    mb = mset.membranes[0]
    assert set(mb.member_ids) == set(ids), "no member may be lost by rejecting the partition"
    assert set(mb.memberships) == set(dominant.member_ids), \
        "chi must come from ONE reference membrane, not the union of a rejected partition"
    assert mb.core_id in dominant.member_ids, \
        "the anchor must be a member the partitioner placed in THIS region"
    assert mb.memberships[mb.core_id] == pytest.approx(max(mb.memberships.values()))
    for nid in rejected:
        assert nid not in mb.memberships, "no chi may be carried over from a rejected membrane"
        assert nid in mb.bridge_ids, "unmeasured members are weakly attached by construction"


def test_reattached_members_carry_no_invented_chi_and_are_bridges():
    """A reattached id has no PCCA+ membership anywhere — recording 0.0 would read as measured.
    It is absent from `memberships` and present in `bridge_ids`, which is a derived judgement
    ('weakly attached') and true by construction."""
    W, ids, lab = _components_graph((8, 8, 3), dust_to_first=0.05)
    dust = {ids[i] for i in range(len(ids)) if lab[i] == 2}
    tree = form_membranes_recursive(W, ids, min_cluster=4, max_depth=1)
    mset = flatten_membrane_tree(tree, W, ids, reattach_dropped=True)

    hosts = [mb for mb in mset.membranes if set(mb.member_ids) & dust]
    assert hosts, "fixture must reattach something"
    for mb in hosts:
        for nid in dust & set(mb.member_ids):
            assert nid not in mb.memberships, "no chi may be fabricated for a reattached id"
            assert nid in mb.bridge_ids
        assert set(mb.memberships) <= set(mb.member_ids)


def test_core_id_is_never_a_reattached_member():
    """`core_id` anchors the engram summary medoid and the heat-retention probe, so it has to be a
    member the partitioner actually placed."""
    W, ids, lab = _components_graph((8, 8, 3), dust_to_first=0.05)
    dust = {ids[i] for i in range(len(ids)) if lab[i] == 2}
    tree = form_membranes_recursive(W, ids, min_cluster=4, max_depth=1)
    mset = flatten_membrane_tree(tree, W, ids, reattach_dropped=True)
    for mb in mset.membranes:
        assert mb.core_id not in dust
        assert mb.core_id in mb.member_ids
        if mb.memberships:
            assert mb.memberships[mb.core_id] == pytest.approx(max(mb.memberships.values()))


# ------------------------------------------------------------------------- (d) the spectrum

def test_eigenvalues_are_the_root_spectrum():
    """A tree has no single spectrum; the root's is the only one that describes the whole
    population, and an empty array is the honest answer when the root never read one."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    mset, tree = form_membranes_recursive_flat(W, ids)
    assert tree.root.mset is not None
    assert np.array_equal(mset.eigenvalues, tree.root.mset.eigenvalues)
    assert mset.chi is None, "the tree released the dense chi; it must not be resurrected"

    small, sids, _ = _block_graph([6], within=0.9, between=0.9)
    tree2 = form_membranes_recursive(small, sids, min_cluster=40)      # stops at the size guard
    assert tree2.root.mset is None
    assert flatten_membrane_tree(tree2, small, sids).eigenvalues.size == 0


# ------------------------------------------------------------- (e) the tree is a return value

def test_recursive_flat_returns_the_mset_and_the_tree_and_nothing_persists_it():
    """`form_membranes_recursive_flat` is the drop-in shape for a `form_membranes` call site: the
    MembraneSet is what consumers read and the tree rides alongside as a RETURN VALUE, so the
    hierarchy stays derived and no snapshot schema has to grow to hold it."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    mset, tree = form_membranes_recursive_flat(W, ids)
    assert isinstance(mset, MembraneSet) and isinstance(tree, MembraneTree)

    again = flatten_membrane_tree(tree, W, ids)
    assert np.array_equal(mset.labels, again.labels)
    assert [m.member_ids for m in mset.membranes] == [m.member_ids for m in again.membranes]
    # the flat set is self-contained: a plain Membrane, not a tree-aware subclass smuggled through
    # the flat contract, so a consumer cannot come to depend on the hierarchy via the MembraneSet
    for mb in mset.membranes:
        assert type(mb) is Membrane


# --------------------------------------------------------------------------- contracts

def test_flatten_is_deterministic():
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    a, _ = form_membranes_recursive_flat(W, ids)
    b, _ = form_membranes_recursive_flat(W, ids)
    assert np.array_equal(a.labels, b.labels)
    assert [m.member_ids for m in a.membranes] == [m.member_ids for m in b.membranes]
    assert [m.core_id for m in a.membranes] == [m.core_id for m in b.membranes]
    assert [m.permeability for m in a.membranes] == [m.permeability for m in b.membranes]
    assert [m.bridge_ids for m in a.membranes] == [m.bridge_ids for m in b.membranes]


def test_the_input_graph_is_not_mutated():
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    before = sp.csr_matrix(W).toarray().copy()
    form_membranes_recursive_flat(W, ids)
    assert np.array_equal(sp.csr_matrix(W).toarray(), before)


def test_tiny_and_degenerate_inputs_do_not_raise():
    empty = MembraneTree(root=form_membranes_recursive(sp.csr_matrix((0, 0)), []).root)
    m0 = flatten_membrane_tree(empty, sp.csr_matrix((0, 0)), [])
    assert m0.membranes == [] and m0.labels.size == 0

    one, oids, _ = _block_graph([1], within=0.9, between=0.9)
    m1, _ = form_membranes_recursive_flat(one, oids)
    assert m1.membranes == [] and m1.label_of("n0") == -1

    zeros = sp.csr_matrix((5, 5))                       # bonded to nothing
    zids = [f"z{i}" for i in range(5)]
    m2, _ = form_membranes_recursive_flat(zeros, zids, min_cluster=1)
    assert m2.membranes == []
    assert list(m2.labels) == [-1] * 5


def test_the_planted_hierarchy_survives_flattening():
    """The point of the recursion: a 3x3x12 planted hierarchy yields leaves pure in the planted
    SUB-label. Flattening must not blend two sub-clusters into one membrane."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    sub_of = {ids[i]: int(s[i]) for i in range(len(ids))}
    mset, _tree = form_membranes_recursive_flat(W, ids)
    assert len(mset.membranes) == 9, [len(m.member_ids) for m in mset.membranes]
    for mb in mset.membranes:
        planted = {sub_of[nid] for nid in mb.member_ids}
        assert len(planted) == 1, f"membrane {mb.index} mixes planted sub-clusters {planted}"
    assert len({mb.core_id for mb in mset.membranes}) == 9


# --------------------------------------------------------------------------- integration

def test_the_ledger_accepts_a_flattened_hierarchy():
    """The adapter's whole purpose: the ledger, which has never heard of a tree, mints one engram
    per leaf and holds their lineage across epochs exactly as it does for a flat fold."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    mset1, _ = form_membranes_recursive_flat(W, ids)

    led = EngramLedger()
    matched1, events1 = led.reconcile(mset1, T(1))
    assert len(matched1) == len(mset1.membranes) == 9
    assert [ev.kind for ev in events1] == ["born"] * 9
    for e in led.living():
        assert e.permeability == pytest.approx(
            next(m.permeability for m in mset1.membranes if m.core_id == e.core_id))

    mset2, _ = form_membranes_recursive_flat(W, ids)         # same graph, next epoch
    matched2, events2 = led.reconcile(mset2, T(2))
    assert sorted(matched2.values()) == sorted(matched1.values()), "lineage must hold"
    assert events2 == []
    assert len(led.living()) == 9
