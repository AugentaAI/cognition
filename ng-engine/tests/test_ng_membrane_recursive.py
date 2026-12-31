"""Recursive membrane formation: split while the level's OWN spectrum has a prominent gap.

The behaviour under test is not "does it produce more clusters" — it is that recursion is driven
by the per-level eigengap and stops when that gap stops standing out. So most of these plant a
KNOWN hierarchy and check it is recovered, rather than asserting on counts from a fixture whose
structure nobody verified.

In a multi-speaker corpus, a speaker name can dominate the embedding geometry.
Once a partition contains a single speaker, the next split can reveal topics.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine.membrane import (DEFAULT_MIN_CLUSTER, MembraneTree, form_membranes,
                                          form_membranes_recursive, gap_prominence_of)


def _block_graph(sizes, within, between, seed=0):
    """A weighted graph with planted blocks: `within` inside a block, `between` across."""
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    lab = np.concatenate([np.full(s, i) for i, s in enumerate(sizes)])
    W = np.where(lab[:, None] == lab[None, :], within, between).astype(float)
    W += rng.normal(0, 1e-6, (n, n))            # break exact ties deterministically
    W = np.abs((W + W.T) / 2)
    np.fill_diagonal(W, 0.0)
    return sp.csr_matrix(W), [f"n{i}" for i in range(n)], lab


def _hierarchical_graph(groups, subs, size, seed=0):
    """`groups` super-clusters, each split into `subs` sub-clusters of `size` nodes.

    Three weight tiers: same-sub > same-group > across-group. That is the structure a recursive
    partitioner should recover as two levels, and a single-level one cannot represent at all.
    """
    rng = np.random.default_rng(seed)
    n = groups * subs * size
    g = np.repeat(np.arange(groups), subs * size)
    s = np.repeat(np.arange(groups * subs), size)
    W = np.full((n, n), 0.02)
    W[g[:, None] == g[None, :]] = 0.35          # same super-cluster
    W[s[:, None] == s[None, :]] = 0.95          # same sub-cluster
    W += rng.normal(0, 1e-6, (n, n))
    W = np.abs((W + W.T) / 2)
    np.fill_diagonal(W, 0.0)
    return sp.csr_matrix(W), [f"n{i}" for i in range(n)], g, s


# --------------------------------------------------------------------------- gap_prominence_of

def test_prominence_is_high_for_a_clean_split_and_low_for_a_blob():
    clean, ids, _ = _block_graph([20, 20, 20], within=0.95, between=0.02)
    blob, bids, _ = _block_graph([60], within=0.6, between=0.6)
    p_clean = gap_prominence_of(form_membranes(clean, ids).eigenvalues)
    p_blob = gap_prominence_of(form_membranes(blob, bids).eigenvalues)
    assert p_clean > p_blob
    assert p_clean >= 1.5          # clears the default gap_prominence


def test_prominence_is_zero_when_there_is_no_interior_gap():
    """Guards the degenerate inputs: a spectrum too short to have an interior gap must report 0.0,
    not raise and not return a number that looks like evidence."""
    assert gap_prominence_of([0.0]) == 0.0
    assert gap_prominence_of([0.0, 0.5]) == 0.0
    assert gap_prominence_of([]) == 0.0


# --------------------------------------------------------------------------- recovery

def test_a_planted_two_level_hierarchy_is_recovered():
    """3 groups x 3 subs x 12 nodes. One level can only see the groups; recursion must find both.

    Deliberately uses the DEFAULT min_cluster: the recovery claim is worth little if it only holds
    at a floor chosen to make it hold. A 12-node sub-cluster is uniform inside, so at the default
    floor of 4 it is eligible to split further and must decline to on its own spectrum."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)

    flat = form_membranes(W, ids)
    assert len({int(x) for x in flat.labels if x >= 0}) == 3, "top level should see the 3 groups"

    tree = form_membranes_recursive(W, ids, max_depth=4)
    assert tree.depth == 2, f"expected 2 levels, got {tree.depth}"
    leaves = tree.leaves()
    assert len(leaves) == 9, f"expected 9 sub-clusters, got {len(leaves)}"

    # every leaf must be pure in the PLANTED sub-label, which is the actual claim
    sub_of = {f"n{i}": int(s[i]) for i in range(len(ids))}
    for leaf in leaves:
        planted = {sub_of[nid] for nid in leaf.member_ids}
        assert len(planted) == 1, f"{leaf.path} mixes planted sub-clusters {planted}"


def test_a_flat_corpus_does_not_get_subdivided():
    """The stopping rule has to actually stop: three clean blocks with NO substructure must yield
    depth 1, or the recursion is manufacturing partitions out of noise."""
    W, ids, _ = _block_graph([25, 25, 25], within=0.9, between=0.02)
    tree = form_membranes_recursive(W, ids)
    assert tree.depth == 1
    assert len(tree.leaves()) == 3
    for leaf in tree.leaves():
        assert "no prominent gap" in leaf.stop_reason or "too small" in leaf.stop_reason


def test_a_single_blob_never_splits():
    W, ids, _ = _block_graph([40], within=0.6, between=0.6)
    tree = form_membranes_recursive(W, ids)
    assert tree.depth == 0
    assert tree.root.is_leaf and tree.root.stop_reason


# --------------------------------------------------------------------------- stopping guards

def test_min_cluster_prevents_splitting_off_dust():
    """The floor has to be reached to be tested. 30+5 with a floor of 8 clears the size guard
    (35 >= 2*8), so `form_membranes` really runs, really finds two membranes, and the 5-node one
    really fails the floor — leaving one admissible part, which is not a split.

    A floor ABOVE half the population would short-circuit at the size guard and never exercise
    this at all, which is what an earlier version of this test did.

    `between=0` on purpose: a c-component graph has c near-zero eigenvalues and the jump out of
    that block is the largest gap, so `auto_num_membranes` returns exactly c (its own documented
    contract). The floor is what is under test here, not the partitioner's borderline judgement."""
    W, ids, _ = _block_graph([30, 5], within=0.9, between=0.0)
    tree = form_membranes_recursive(W, ids, min_cluster=8)
    assert tree.root.is_leaf
    assert "part(s) of >= 8" in tree.root.stop_reason, tree.root.stop_reason
    # a LEAF keeps everything it was given: stopping must not lose the 5
    assert set(tree.root.member_ids) == set(ids)
    assert tree.root.dropped == {}


def test_the_size_guard_stops_before_the_spectrum_is_read():
    """The other half of the floor: too few members for two admissible parts, decided without
    computing anything."""
    W, ids, _ = _block_graph([30, 30], within=0.9, between=0.02)
    tree = form_membranes_recursive(W, ids, min_cluster=40)
    assert tree.root.is_leaf
    assert "too small to split (60 < 80)" == tree.root.stop_reason
    assert tree.root.prominence is None, "a spectrum that was never read is not a prominence of 0"


def test_members_left_behind_by_a_split_are_recorded_not_dropped():
    """A split hands only the admissible parts down. 30/25/5 with a floor of 8 splits into two
    children covering 55 of 60 ids — and the 5 that reach no child must be attributable, with a
    reason, or the hierarchy silently truncates exactly where it claims not to.

    Three components (`between=0`) so `auto_num_membranes` returns exactly 3 by its documented
    component contract: this test is about what happens to a below-floor part, and must not be
    able to fail for the unrelated reason that the partitioner read the spectrum differently."""
    W, ids, lab = _block_graph([30, 25, 5], within=0.95, between=0.0)
    tree = form_membranes_recursive(W, ids, min_cluster=8, max_depth=1)
    assert len(tree.root.children) == 2, "the two admissible blocks must both become children"

    dust = {ids[i] for i in range(len(ids)) if lab[i] == 2}
    placed = {nid for c in tree.root.children for nid in c.member_ids}
    assert placed == set(ids) - dust
    assert set(tree.root.dropped) == dust, "the below-floor block is what should be left behind"
    for why in tree.root.dropped.values():
        assert "< 8 members" in why

    assert set(tree.leaf_of()).isdisjoint(tree.dropped_ids())
    assert set(tree.leaf_of()) | set(tree.dropped_ids()) == set(ids)
    for nid in dust:
        assert tree.dropped_ids()[nid].startswith("root: ")


def test_max_depth_is_a_hard_guard():
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    tree = form_membranes_recursive(W, ids, max_depth=1)
    assert tree.depth == 1
    assert any("max_depth" in (n.stop_reason or "") for n in tree.walk())


def test_every_leaf_records_why_it_stopped():
    """A leaf with no reason is a silent truncation, which is the failure mode that makes a
    hierarchy untrustworthy — you cannot tell 'no structure' from 'gave up'."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    for leaf in form_membranes_recursive(W, ids).leaves():
        assert leaf.stop_reason, f"{leaf.path} is a leaf with no recorded reason"


# --------------------------------------------------------------------------- contracts

def test_leaves_partition_the_population_exactly_once():
    """Coverage, not just non-duplication: `<= set(ids)` would pass on a tree that lost half the
    corpus. Leaves plus recorded drops must equal the input EXACTLY."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    tree = form_membranes_recursive(W, ids)
    seen = [nid for leaf in tree.leaves() for nid in leaf.member_ids]
    assert len(seen) == len(set(seen)), "a node appears in two leaves"
    assert set(seen) | set(tree.dropped_ids()) == set(ids), "the tree lost ids without saying so"
    assert set(seen).isdisjoint(tree.dropped_ids())
    for nid, why in tree.dropped_ids().items():
        assert why.strip(), f"{nid} left the tree with no recorded reason"
    assert tree.leaf_of() == {nid: leaf.path for leaf in tree.leaves()
                              for nid in leaf.member_ids}


def test_paths_are_stable_and_hierarchical():
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    tree = form_membranes_recursive(W, ids)
    for node in tree.walk():
        for child in node.children:
            assert child.path.startswith(node.path + ".")
            assert child.depth == node.depth + 1
            assert set(child.member_ids) <= set(node.member_ids)


def test_children_are_ordered_largest_first():
    """Path suffixes must mean the same thing across runs, or a report's `root.0` is not
    comparable to yesterday's."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12, seed=7)
    tree = form_membranes_recursive(W, ids)
    for node in tree.walk():
        if node.children:
            sizes = [c.size for c in node.children]
            assert sizes == sorted(sizes, reverse=True)


def test_recursion_is_deterministic():
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12, seed=3)
    a = form_membranes_recursive(W, ids)
    b = form_membranes_recursive(W, ids)
    assert a.leaf_of() == b.leaf_of()
    assert [n.path for n in a.walk()] == [n.path for n in b.walk()]


def test_the_input_graph_is_not_mutated():
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    before = W.copy().toarray()
    form_membranes_recursive(W, ids)
    assert np.array_equal(W.toarray(), before)


def test_the_root_split_matches_plain_form_membranes():
    """Recursion must not change what the FIRST level does — it is the same call, so a corpus
    folded today must keep the membranes it had before this existed."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    flat = form_membranes(W, ids)
    tree = form_membranes_recursive(W, ids)
    flat_groups = {frozenset(mb.member_ids) for mb in flat.membranes}
    tree_groups = {frozenset(c.member_ids) for c in tree.root.children}
    assert tree_groups == flat_groups


def test_unmembraned_nodes_are_not_recursed_into_or_invented():
    """Isolated nodes take label -1 and belong to no membrane; they must not appear in a leaf —
    and, being absent from every leaf, must appear in `dropped_ids()` with the reason."""
    W, ids, _ = _block_graph([20, 20], within=0.9, between=0.02)
    dense = W.toarray()
    dense[-1, :] = dense[:, -1] = 0.0            # isolate the last node
    tree = form_membranes_recursive(sp.csr_matrix(dense), ids)
    assert ids[-1] not in tree.leaf_of()
    assert "unmembraned" in tree.dropped_ids()[ids[-1]]
    assert set(tree.leaf_of()) | set(tree.dropped_ids()) == set(ids)


def test_a_node_with_no_bonds_says_so_instead_of_reporting_a_prominence():
    """A subgraph with fewer than two bonded members produces an EMPTY spectrum, so its
    prominence is 0.0 by construction — a number that was never a judgement about a gap. The
    recorded reason must name the real cause, since the reason is the part a reader trusts."""
    n = 12
    tree = form_membranes_recursive(sp.csr_matrix((n, n)), [f"n{i}" for i in range(n)],
                                    min_cluster=2)
    assert tree.root.is_leaf
    assert "no bonded structure" in tree.root.stop_reason, tree.root.stop_reason
    assert "prominence" not in tree.root.stop_reason


def test_prominence_is_none_where_no_spectrum_was_computed():
    """`0.0` on a size- or depth-terminated leaf reads as 'measured and flat'. Only leaves whose
    own spectrum was actually read carry a number."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    tree = form_membranes_recursive(W, ids, max_depth=1)
    assert tree.root.prominence is not None and tree.root.prominence > 0
    for child in tree.root.children:
        assert child.stop_reason.startswith("max_depth")
        assert child.prominence is None


def test_the_dense_chi_is_released_but_soft_memberships_survive():
    """One MembraneSet is retained per node; the n x m `chi` of each is not something a
    large fold should carry. Per-member soft membership is still on the Membrane."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=3, size=12)
    tree = form_membranes_recursive(W, ids)
    for node in tree.walk():
        if node.mset is None:
            continue
        assert node.mset.chi is None
        for mb in node.mset.membranes:
            assert set(mb.memberships) == set(mb.member_ids)


@pytest.mark.parametrize("n", [0, 1, 3])
def test_tiny_inputs_do_not_raise(n):
    """`min_cluster=1` on purpose: at the default floor every one of these exits at the size
    guard and the spectral path is never reached, so the degenerate inputs it exists to survive
    would go untested."""
    W, ids, _ = _block_graph([n] if n else [1], within=0.9, between=0.02)
    ids = ids[:n]
    W = sp.csr_matrix(W.toarray()[:n, :n]) if n else sp.csr_matrix((0, 0))
    tree = form_membranes_recursive(W, ids, min_cluster=1)
    assert isinstance(tree, MembraneTree)
    assert set(tree.leaf_of()) | set(tree.dropped_ids()) == set(ids)
    for leaf in tree.leaves():
        assert leaf.stop_reason


# --------------------------------------------------------------------------- the default floor

def test_the_default_min_cluster_is_four():
    """The minimum leaf size balances spectral resolution against small clusters."""
    assert DEFAULT_MIN_CLUSTER == 4
    import inspect
    sig = inspect.signature(form_membranes_recursive)
    assert sig.parameters["min_cluster"].default == DEFAULT_MIN_CLUSTER


def test_lowering_the_floor_shifts_stops_from_size_to_the_eigengap():
    """The floor and the eigengap compete to terminate a branch. This pins the DIRECTION of that
    trade — the property the default was chosen on — without asserting exact counts, which are
    corpus-specific and would make this a change-detector."""
    W, ids, g, s = _hierarchical_graph(groups=3, subs=4, size=10, seed=11)

    def stops(mc):
        leaves = form_membranes_recursive(W, ids, min_cluster=mc, max_depth=8).leaves()
        by_size = sum(1 for l in leaves if "too small" in (l.stop_reason or ""))
        return len(leaves), by_size

    n_hi, size_hi = stops(10)
    n_lo, size_lo = stops(2)
    assert n_lo >= n_hi, "a lower floor cannot yield fewer leaves"
    assert (size_hi / max(n_hi, 1)) >= (size_lo / max(n_lo, 1)), \
        "lowering the floor must not INCREASE the share of size-terminated leaves"
