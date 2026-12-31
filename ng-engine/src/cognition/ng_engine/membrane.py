"""NG — membrane formation: metastable regions of the bond graph.

A MEMBRANE is a low-permeability metastable region of the diffusion process, extracted by the
spectral pipeline (normalized Laplacian → dominant eigenvectors → PCCA+ soft membership). The
spectral machinery lives in `_kernel/membrane_topology.py`. Key quantities:

  CUT           the partition (S, Sᶜ) itself. Its CUT-SET ∂S, the bonds with one end in S and
                the other outside, is the membrane's wall; its CUT WEIGHT
                w(∂S) = Σ_{i∈S, j∉S} w_ij is their total weight. "Cut" never means the other two.
  PERMEABILITY  φ(S) = w(∂S)/min(vol)           low = strong wall; for the smaller side, φ(S)
                                                IS the initial rate at which the membrane leaks
                                                heat (heat.py). Long-run trapping is measured,
                                                not derived from Cheeger.
  STRENGTH      1/(permeability+ε)·log1p(size)  emergent: fewer members or leakier walls
                                                ⇒ weaker engram, by construction

Formation runs over the EFFECTIVE bond weights (semantic × plasticity), so consolidation and
decay reshape membranes. The same operator that traps heat
is the one plasticity edits and forgetting shrinks.

Isolated exp-nodes (no surviving bonds) take label −1: unmembraned. They are handled by the
forgetting sweep, never fed to the eigensolver (no divide-by-zero path exists).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from ._kernel import membrane_topology as _topology
from ._kernel import laplacian as _v2lap
from ._kernel import spectral as _v2spec

from .interpret import MembraneProfile

# Permeability floor for the strength formula: even a perfectly sealed membrane (an entire
# connected component: empty cut-set, w(∂S) = 0) has finite, interpretable strength.
PERM_EPS = 0.05

#: Score every membrane's permeability from one pass over the bonded subgraph
#: (`_topology.permeabilities`) instead of one full rescan per membrane: under the token
#: cap a fold scores thousands of parts, 2.3 s of a 20k-claim capped genesis. The values are equal
#: bit for bit either way; False restores the per-membrane calls, which the parity tests compare.
BATCHED_PERMEABILITY = True

#: Use a larger Krylov basis for clustered spectra. The partition only needs hard
#: labels and a prominent eigengap, so a tolerance of 1e-8 suffices here.
#: The heat spectrum keeps tol=0.
MEMBRANE_EIG_TOL = 1e-8
MEMBRANE_EIG_NCV = 40


def _permeability_of(sub: sp.spmatrix, sub_labels: np.ndarray, parts) -> Dict[int, float]:
    """phi(S) of each membrane in `parts` over the bonded subgraph `sub` -- batched, or one
    `_topology.permeability` call each with BATCHED_PERMEABILITY off."""
    parts = [int(s) for s in parts]
    if BATCHED_PERMEABILITY:
        return _topology.permeabilities(sub, sub_labels, parts)
    return {s: float(_topology.permeability(sub, sub_labels, s)) for s in parts}


def membrane_strength(permeability: float, size: int) -> float:
    """Emergent engram strength: better walls and more supporting experiences ⇒ stronger.
    Shrinks automatically as forgetting removes members — weakness is not designed in, it
    falls out of the surviving contents."""
    return float(1.0 / (max(0.0, permeability) + PERM_EPS) * np.log1p(max(0, size)))


@dataclass
class Membrane:
    """One membrane at one consolidation epoch."""
    index: int
    member_ids: List[str]
    memberships: Dict[str, float]        # soft chi of each member toward this membrane
    permeability: float                  # φ(S): LOW = strong wall
    core_id: str                         # highest-membership member (the membrane's anchor)
    size: int = 0
    strength: float = 0.0
    bridge_ids: List[str] = field(default_factory=list)   # members with chi < 0.7 (shared)

    def __post_init__(self):
        self.size = len(self.member_ids)
        self.strength = membrane_strength(self.permeability, self.size)


@dataclass
class MembraneSet:
    """The formation result: labels aligned to `ids` (−1 = unmembraned), plus per-membrane
    objects and the spectrum that produced them."""
    ids: List[str]
    labels: np.ndarray
    membranes: List[Membrane]
    eigenvalues: np.ndarray
    chi: Optional[np.ndarray] = None     # soft memberships over the bonded subgraph
    #: What the capped stage split (`apply_cap`): one record per former membrane that was
    #: over the cap -- its former index, the indices of the parts that replaced it, its token
    #: volume, and any claim over the cap on its own. Empty without a cap, or when nothing was over.
    cap_splits: List[dict] = field(default_factory=list)

    def label_of(self, node_id: str) -> int:
        try:
            return int(self.labels[self.ids.index(node_id)])
        except ValueError:
            return -1


def form_membranes(W_eff: sp.spmatrix, ids: Sequence[str], kmax: int = 10,
                   m_override: Optional[int] = None, gap_prominence: float = 1.5,
                   bridge_chi: float = 0.7) -> MembraneSet:
    """Form membranes from the effective bond graph. Deterministic; reuses v2's committed
    spectral core (normalized_sym → smallest_eigpairs → to_random_walk → auto_num_membranes →
    pcca_plus → hard_labels → permeability) over the bonded subgraph only."""
    ids = list(ids)
    n = len(ids)
    labels = np.full(n, -1, dtype=int)
    if n == 0:
        return MembraneSet(ids=ids, labels=labels, membranes=[], eigenvalues=np.zeros(0))

    W = sp.csr_matrix(W_eff).astype(np.float64)
    deg = np.asarray(W.sum(axis=1)).ravel()
    bonded = np.flatnonzero(deg > 0)

    if bonded.size < 2:                              # no spectral structure to read
        return MembraneSet(ids=ids, labels=labels, membranes=[], eigenvalues=np.zeros(0))

    sub = W[np.ix_(bonded, bonded)].tocsr()
    l_sym, d_inv_sqrt = _v2lap.normalized_sym(sub)
    m_eig = int(min(bonded.size, kmax + 1))
    vals, phi = _v2spec.smallest_eigpairs(l_sym, m_eig, tol=MEMBRANE_EIG_TOL, ncv=MEMBRANE_EIG_NCV)
    psi = _v2spec.to_random_walk(phi, d_inv_sqrt)

    if m_override is not None:
        m = int(max(1, min(m_override, bonded.size)))
    else:
        m = _topology.auto_num_membranes(vals, min(kmax, bonded.size),
                                         gap_prominence=gap_prominence)
    chi = _topology.pcca_plus(psi, m)
    sub_labels = _topology.hard_labels(chi)
    labels[bonded] = sub_labels

    membranes: List[Membrane] = []
    perm_of = _permeability_of(sub, sub_labels, np.unique(sub_labels[sub_labels >= 0]))
    for s in range(chi.shape[1]):
        member_sub = np.flatnonzero(sub_labels == s)
        if member_sub.size == 0:
            continue
        member_ids = [ids[bonded[i]] for i in member_sub]
        member_chi = {ids[bonded[i]]: float(chi[i, s]) for i in member_sub}
        perm = float(perm_of[s])
        core_sub = member_sub[int(np.argmax(chi[member_sub, s]))]
        bridges = [ids[bonded[i]] for i in member_sub if chi[i, s] < bridge_chi]
        membranes.append(Membrane(index=s, member_ids=member_ids, memberships=member_chi,
                                  permeability=perm, core_id=ids[bonded[core_sub]],
                                  bridge_ids=bridges))
    return MembraneSet(ids=ids, labels=labels, membranes=membranes, eigenvalues=vals, chi=chi)


def membrane_profiles(mset: MembraneSet, t_str: str,
                      heat_by_membrane: Optional[Dict[int, float]] = None,
                      retention_by_membrane: Optional[Dict[int, float]] = None,
                      engram_of_membrane: Optional[Dict[int, str]] = None,
                      class_of_node: Optional[Dict[str, str]] = None
                      ) -> List[MembraneProfile]:
    """Interpretable profile per membrane (wall quality, heat, retention, class mix)."""
    out = []
    for mb in mset.membranes:
        mix: Dict[str, int] = {}
        if class_of_node:
            for nid in mb.member_ids:
                c = class_of_node.get(nid, "semantic")
                mix[c] = mix.get(c, 0) + 1
        out.append(MembraneProfile(
            t=t_str, membrane_index=mb.index,
            engram_id=(engram_of_membrane or {}).get(mb.index),
            member_ids=list(mb.member_ids), permeability=round(mb.permeability, 4),
            strength=round(mb.strength, 3),
            heat=round((heat_by_membrane or {}).get(mb.index, 0.0), 4),
            retention=(round(retention_by_membrane[mb.index], 4)
                       if retention_by_membrane and mb.index in retention_by_membrane else None),
            core_id=mb.core_id, bridge_ids=list(mb.bridge_ids), class_mix=mix))
    return out


# --------------------------------------------------------------------------- recursive formation

def gap_prominence_of(vals: Sequence[float], kmax: int = 10) -> float:
    """How much the best eigengap stands out: best interior gap / mean gap.

    The SAME quantity `_topology.auto_num_membranes` thresholds against `gap_prominence` to decide
    between "m membranes" and "one blob" -- exposed as a number so a recursion can report WHY it
    stopped instead of only that it did. Returns 0.0 when there is no interior gap to speak of.
    """
    v = np.asarray(vals, dtype=np.float64)
    K = int(max(1, min(kmax, len(v) - 1)))
    if K < 2:
        return 0.0
    gaps = np.diff(v[: K + 1])
    interior = gaps[1:]                      # the trivial lambda_0 -> lambda_1 gap is not evidence
    if interior.size == 0 or not np.any(gaps > 0):
        return 0.0
    mean_gap = float(np.mean(gaps[gaps > 0]))
    return float(interior.max() / mean_gap) if mean_gap > 0 else 0.0


@dataclass
class MembraneNode:
    """One node of a recursive partition: a set of ids, and how it was (or was not) split."""
    path: str                                  # "root", "root.0", "root.0.2" -- stable identity
    depth: int
    member_ids: List[str]
    prominence: Optional[float]                # of THIS node's own spectrum; None = never computed
    stop_reason: Optional[str] = None          # set iff this is a leaf
    mset: Optional[MembraneSet] = None         # the split behind `children` (dense `chi` released;
                                               # per-member soft chi survives on each Membrane)
    children: List["MembraneNode"] = field(default_factory=list)
    #: `member id -> why it reached no child`, for members this node's split left behind: either
    #: unmembraned (-1) or in a membrane below the `min_cluster` floor. Empty at a leaf, which
    #: keeps ALL its members. A dropped id is in no descendant and in no leaf -- recorded here so
    #: the loss is visible and attributable instead of silent.
    dropped: Dict[str, str] = field(default_factory=dict)

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def size(self) -> int:
        return len(self.member_ids)


@dataclass
class MembraneTree:
    """A hierarchy of membranes, each level formed by the SAME spectral partitioner applied to the
    induced subgraph of the level above.

    On a corpus where every claim names its speaker, the strongest partition can be
    by speaker. Inside each speaker's cluster the name is constant, allowing a second
    partition to reveal topics.

    Depth is NOT a parameter to tune to taste: each node splits only while its own spectrum has a
    prominent gap, so different branches legitimately stop at different depths. `max_depth` is a
    runaway guard, not the intended control."""
    root: MembraneNode

    def walk(self):
        stack = [self.root]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.children))

    def leaves(self) -> List[MembraneNode]:
        return [n for n in self.walk() if n.is_leaf]

    @property
    def depth(self) -> int:
        """Deepest level reached; a root that never split has depth 0."""
        return max(n.depth for n in self.walk())

    def leaf_of(self) -> Dict[str, str]:
        """`node_id -> leaf path`. Every id that REACHES a leaf appears in exactly one leaf, so
        this is a genuine partition -- but of the ids that survived every split above them, not
        automatically of the input.

        A split leaves an id behind when it is unmembraned (label -1) or lands in a membrane below
        the `min_cluster` floor. Those ids are absent here and enumerated, with the node and the
        reason, by `dropped_ids()`. The two are disjoint and together cover the input exactly:

            set(tree.leaf_of()) | set(tree.dropped_ids()) == set(ids)

        so a caller using this as a flat labelling can always account for what is missing.
        """
        return {nid: leaf.path for leaf in self.leaves() for nid in leaf.member_ids}

    def dropped_ids(self) -> Dict[str, str]:
        """`node_id -> "path: why"` for every id a split left behind. The complement of
        `leaf_of()`; empty when every input id reached a leaf."""
        return {nid: f"{node.path}: {why}"
                for node in self.walk() for nid, why in node.dropped.items()}


#: Minimum admissible part size. Smaller values let the eigengap test guide more
#: splits but can leave too few claims per leaf for a useful summary.
DEFAULT_MIN_CLUSTER = 4


def _dropped_by(mset: MembraneSet, parts: List[Membrane], member_ids: List[str],
                min_cluster: int) -> Dict[str, str]:
    """Members this split placed in no child, each with the reason it was left behind.

    A successful split hands only the admissible parts down. Whatever is not in one of them --
    an unmembraned member, or a member of a below-floor membrane -- leaves the tree here, and the
    whole point of recording a stop reason is lost if that departure is not recorded too.
    """
    kept = {nid for mb in parts for nid in mb.member_ids}
    label_of = {nid: int(lab) for nid, lab in zip(mset.ids, mset.labels)}
    size_of = {mb.index: len(mb.member_ids) for mb in mset.membranes}
    dropped: Dict[str, str] = {}
    for nid in member_ids:                       # member order, so the map is deterministic
        if nid in kept:
            continue
        lab = label_of.get(nid, -1)
        dropped[nid] = ("unmembraned (no bond inside this node placed it)" if lab < 0 else
                        f"membrane {lab} holds {size_of.get(lab, 0)} < {min_cluster} members")
    return dropped


def form_membranes_recursive(W_eff: sp.spmatrix, ids: Sequence[str], *,
                             kmax: int = 10, gap_prominence: float = 1.5,
                             min_cluster: int = DEFAULT_MIN_CLUSTER,
                             max_depth: int = 4) -> MembraneTree:
    """Recursively partition the bond graph, splitting a node only while its OWN spectrum has a
    prominent eigengap.

    Purely additive: `form_membranes` is called unchanged at every level, on the induced subgraph
    `W_eff[S, S]`. Nothing is re-embedded, re-bonded or re-weighted -- the question asked at each
    step is exactly "given only the edges inside S, what is the most prominent partition of S".

    A node becomes a LEAF when any of these holds, and the reason is recorded on it:
      * fewer than `2 * min_cluster` members -- a split could not produce two admissible parts;
      * `auto_num_membranes` found no gap clearing `gap_prominence` -- the real stopping criterion;
      * the induced subgraph has no bonded structure at all (fewer than two members with a bond
        inside the node), so there was no spectrum to read;
      * a gap WAS accepted but PCCA+ left a single membrane occupied -- the partitioner collapsed;
      * fewer than two parts survive the `min_cluster` floor -- splitting off dust is not a split;
      * `max_depth` reached -- a runaway guard, not the intended control;
      * the split reproduces the parent exactly -- degenerate, and without this check a
        non-shrinking partition would recurse forever.

    The recorded reason names the CAUSE, never a proxy for it: a node whose induced subgraph has
    no bonded structure at all says so, rather than reporting a prominence of 0.00 that was never
    a judgement about a gap. `prominence` is None on the leaves that stopped before any spectrum
    was computed (too small, max_depth), because 0.0 there would read as "measured and flat".

    A split does not always place every member. Unmembraned members (label -1) and members of a
    membrane below the `min_cluster` floor reach no child; each is recorded on the parent's
    `dropped` map with the reason, and surfaced by `MembraneTree.dropped_ids()`, so
    `leaf_of()` plus `dropped_ids()` account for the input exactly. Leaves keep all their members,
    so nothing is dropped by stopping.

    The dense `chi` of each retained `MembraneSet` is released (the tree keeps one MembraneSet per
    internal node, and n x m of them is real memory on a large fold); every member's soft
    membership toward its own membrane survives on `Membrane.memberships`.
    """
    ids = list(ids)
    W = sp.csr_matrix(W_eff)
    pos = {nid: i for i, nid in enumerate(ids)}

    def no_split_reason(mset: MembraneSet, m_requested: int, prom: float, n_parts: int) -> str:
        """Why THIS node could not be split, distinguishing causes a membrane count conflates."""
        if mset.eigenvalues.size == 0:
            return "no bonded structure (fewer than 2 members have a bond inside this node)"
        if m_requested < 2:                      # auto_num_membranes declined: the real criterion
            return f"no prominent gap (prominence {prom:.2f} < {gap_prominence})"
        if len(mset.membranes) < 2:              # a gap was accepted, but PCCA+ filled one column
            return (f"partitioner collapsed to one membrane (a gap at m={m_requested} was "
                    f"accepted, but only one membrane came out occupied)")
        return f"only {n_parts} part(s) of >= {min_cluster} members"

    def build(member_ids: List[str], depth: int, path: str) -> MembraneNode:
        n = len(member_ids)
        if n < 2 * min_cluster:
            return MembraneNode(path, depth, member_ids, None,
                                stop_reason=f"too small to split ({n} < {2 * min_cluster})")
        if depth >= max_depth:
            return MembraneNode(path, depth, member_ids, None,
                                stop_reason=f"max_depth {max_depth} reached")

        idx = np.array([pos[nid] for nid in member_ids], dtype=int)
        sub = W[np.ix_(idx, idx)].tocsr()
        mset = form_membranes(sub, member_ids, kmax=kmax, gap_prominence=gap_prominence)
        prom = gap_prominence_of(mset.eigenvalues, kmax=kmax)
        m_requested = 0 if mset.chi is None else int(mset.chi.shape[1])
        mset.chi = None                          # released; see the docstring

        parts = [mb for mb in mset.membranes if len(mb.member_ids) >= min_cluster]
        if len(parts) < 2:
            return MembraneNode(path, depth, member_ids, prom, mset=mset,
                                stop_reason=no_split_reason(mset, m_requested, prom, len(parts)))
        if any(len(mb.member_ids) == n for mb in parts):
            return MembraneNode(path, depth, member_ids, prom, mset=mset,
                                stop_reason="degenerate split (a part equals the parent)")

        node = MembraneNode(path, depth, member_ids, prom, mset=mset,
                            dropped=_dropped_by(mset, parts, member_ids, min_cluster))
        # Largest first, so `path` suffixes are stable under re-runs and readable in a report.
        for j, mb in enumerate(sorted(parts, key=lambda p: len(p.member_ids), reverse=True)):
            node.children.append(build(list(mb.member_ids), depth + 1, f"{path}.{j}"))
        return node

    return MembraneTree(root=build(ids, 0, "root"))


# ------------------------------------------------- flattening a tree back into a flat MembraneSet

def _leaf_chi(tree: MembraneTree) -> Dict[str, Dict[str, float]]:
    """`leaf path -> {member id: soft chi}`, from the split that CREATED the leaf.

    A `MembraneNode` does not carry its own `Membrane` -- the object holding a leaf's soft
    memberships lives in its PARENT's `mset`, matched here by member set rather than by child
    order so the mapping does not depend on `min_cluster` or on how `build` sorted the parts.

    A leaf with no parent (a root that never split) has no such membrane, so its OWN `mset` is
    used instead -- but only ONE membrane of it, never a union. That mset is often the m=1
    formation a flat fold would have produced, chi included; it is NOT always, because two stop
    reasons (`only N part(s) of >= min_cluster` and `degenerate split`) reject a partition while
    keeping every member, leaving several membranes behind. See the branch below for why merging
    them is wrong. A root leaf that stopped BEFORE any spectrum existed (too small, `max_depth=0`)
    has no chi anywhere and is absent here -- the caller must not invent one.
    """
    out: Dict[str, Dict[str, float]] = {}
    for node in tree.walk():
        if node.mset is None:
            continue
        if node.children:                        # the split that created each child
            by_members = {frozenset(mb.member_ids): mb for mb in node.mset.membranes}
            for child in node.children:
                mb = by_members.get(frozenset(child.member_ids))
                if mb is not None:
                    out[child.path] = dict(mb.memberships)
        elif node.path not in out:               # a leaf that read a spectrum but did not split
            # ONE membrane's chi, never a union of several. A leaf can reach here holding a
            # MULTI-membrane mset -- `only N part(s) of >= min_cluster` and `degenerate split`
            # both reject the partition while keeping every member -- and merging those maps puts
            # values measured against DIFFERENT reference membranes into one map that `core_id`
            # then takes an argmax over. That comparison is meaningless, and the failure is not
            # theoretical: a below-floor sub-membrane is crisp (chi -> 1.0) precisely because it
            # was too small and too separated to keep, so it out-scores the main body and CAPTURES
            # `core_id` -- the anchor for the summary medoid and the heat-retention probe, which
            # has to be a member the partitioner placed in THIS region.
            #
            # So the DOMINANT membrane (most members; ties -> lowest index) supplies the chi and
            # members of the rejected ones get none. That is the treatment a reattached id already
            # gets, for the same reason: absent from `memberships`, present in `bridge_ids`, never
            # `core_id`. When the mset holds a single membrane this IS that membrane, unchanged.
            dominant = max(node.mset.membranes, key=lambda mb: (len(mb.member_ids), -mb.index),
                           default=None)
            if dominant is not None and dominant.memberships:
                out[node.path] = dict(dominant.memberships)
    return out


def _affinity_by_label(W: sp.csr_matrix, row: int, labels: np.ndarray, n_labels: int) -> np.ndarray:
    """Total effective bond weight from one node into each labelled region."""
    r = W.getrow(row).tocoo()
    tot = np.zeros(max(n_labels, 1), dtype=np.float64)
    for j, w in zip(r.col, r.data):
        lab = int(labels[j])
        if 0 <= lab < n_labels:
            tot[lab] += float(w)
    return tot


def flatten_membrane_tree(tree: MembraneTree, W_eff: sp.spmatrix, ids: Sequence[str], *,
                          reattach_dropped: bool = True,
                          bridge_chi: float = 0.7) -> MembraneSet:
    """Project a `MembraneTree`'s LEAVES onto the flat `MembraneSet` every consumer already reads.

    The leaves of a tree are a partition, so the hierarchy can be handed to the ledger, the heat
    field and the profiles without any of them learning what a tree is. What this must NOT do is
    reuse the leaf's own numbers, because two of them mean something different inside a tree:

    PERMEABILITY IS RECOMPUTED AGAINST THE WHOLE GRAPH. A leaf's parent measured phi(S) on the
    INDUCED subgraph, so its cut weight counted only the bonds to the leaf's siblings and was
    blind to every bond leaving the parent. phi feeds `membrane_strength`, which feeds engram
    strength and the weakened/forgotten lineage, so carrying that number up would understate the
    cut weight and inflate strength -- worse the deeper the leaf. It is recomputed here over the bonded subgraph, the
    same convention `form_membranes` uses.

    LABELS FOLLOW THE `form_membranes` CONVENTION. Leaf indices are assigned in tree-path order
    (`root.0` before `root.1.0`): stable across runs, and readable against a report. Membrane
    indices are NOT identity -- `EngramLedger.reconcile` matches on member-set Jaccard, so leaf
    numbering may churn between epochs exactly as PCCA+ column order already does. A never-bonded
    id takes label -1, as it does in a flat fold, so a tree whose root never split flattens to
    the same MembraneSet a flat fold would have produced.

    SOFT MEMBERSHIPS ARE PARENT-LOCAL, AND SAID TO BE. `Membrane.memberships` carries the chi from
    the split that created the leaf, which is a statement about that leaf's siblings only: a
    depth-3 chi is not comparable to a depth-1 one. For a leaf no split created (a root, or one
    whose own partition was rejected) it is that leaf's own DOMINANT membrane -- one reference
    membrane, never a union of several; `_leaf_chi` says why. They are kept because the only
    consumers are reporting and `bridge_ids`; recomputing a comparable global chi would mean a
    PCCA+ over the whole graph at m=len(leaves), which is the flat fold this exists to avoid. The
    dense `chi` matrix is `None` for the same reason -- the tree releases it during formation.

    REATTACHED MEMBERS CARRY NO INVENTED CHI. With `reattach_dropped`, an id the `min_cluster`
    floor left behind (`MembraneTree.dropped_ids()`) rejoins the leaf it has the greatest total
    effective bond weight into -- otherwise it stays unmembraned, in no engram and exposed to the
    forgetting sweep, which silently shrinks the retrieval pool. Reattachment is a graph-affinity
    judgement, not a PCCA+ measurement, so a reattached id is absent from `memberships` and
    present in `bridge_ids` (weakly attached by construction), and is never chosen as `core_id`:
    the core anchors the summary medoid and the heat-retention probe, and must be a member the
    partitioner actually placed. Affinities are read from the pre-reattachment labelling and
    applied together, so the result does not depend on iteration order.

    `eigenvalues` is the ROOT's spectrum -- a tree has no single spectrum, and the top split's is
    the only one that describes the whole population.
    """
    ids = list(ids)
    n = len(ids)
    labels = np.full(n, -1, dtype=int)
    if n == 0:
        return MembraneSet(ids=ids, labels=labels, membranes=[], eigenvalues=np.zeros(0))

    W = sp.csr_matrix(W_eff).astype(np.float64)
    pos = {nid: i for i, nid in enumerate(ids)}
    deg = np.asarray(W.sum(axis=1)).ravel()
    bonded = deg > 0

    root_vals = (tree.root.mset.eigenvalues if tree.root.mset is not None else np.zeros(0))

    # 1) leaf populations, in path order. Never-bonded ids are unmembraned by the flat fold's own
    #    convention, so they are dropped from the population rather than carried into an engram.
    kept: List[MembraneNode] = []
    pops: List[List[str]] = []
    for leaf in tree.leaves():
        members = [nid for nid in leaf.member_ids if nid in pos and bonded[pos[nid]]]
        if members:
            kept.append(leaf)
            pops.append(members)
    if not pops:
        return MembraneSet(ids=ids, labels=labels, membranes=[], eigenvalues=root_vals)

    for s, members in enumerate(pops):
        for nid in members:
            labels[pos[nid]] = s

    # 2) reattach what the floor dropped, decided against the labelling ABOVE (order-independent).
    reattached: Dict[str, int] = {}
    if reattach_dropped:
        placed = labels.copy()
        for nid in sorted(tree.dropped_ids()):
            p = pos.get(nid)
            if p is None or not bonded[p] or placed[p] >= 0:
                continue
            tot = _affinity_by_label(W, p, placed, len(pops))
            if tot.max() > 0:
                reattached[nid] = int(np.argmax(tot))      # ties -> lowest leaf index
        for nid, s in reattached.items():
            labels[pos[nid]] = s

    # 3) phi(S) over the bonded subgraph — the convention form_membranes uses.
    bonded_idx = np.flatnonzero(bonded)
    sub = W[np.ix_(bonded_idx, bonded_idx)].tocsr()
    sub_labels = labels[bonded_idx]

    chi_by_path = _leaf_chi(tree)
    membranes: List[Membrane] = []
    perm_of = _permeability_of(sub, sub_labels, range(len(kept)))
    for s, (leaf, members) in enumerate(zip(kept, pops)):
        extra = sorted(nid for nid, lab in reattached.items() if lab == s)
        member_ids = members + extra
        chi_map = chi_by_path.get(leaf.path, {})
        memberships = {nid: float(chi_map[nid]) for nid in members if nid in chi_map}
        perm = float(perm_of[s])
        # Highest measured membership anchors the membrane; a leaf with no chi anywhere (a root
        # that stopped before any spectrum) falls back to its first member rather than to a
        # fabricated one.
        core_id = (max(sorted(memberships), key=lambda nid: memberships[nid])
                   if memberships else member_ids[0])
        bridges = [nid for nid in member_ids if memberships.get(nid, 0.0) < bridge_chi]
        membranes.append(Membrane(index=s, member_ids=member_ids, memberships=memberships,
                                  permeability=perm, core_id=core_id, bridge_ids=bridges))
    return MembraneSet(ids=ids, labels=labels, membranes=membranes, eigenvalues=root_vals,
                       chi=None)


def form_membranes_recursive_flat(W_eff: sp.spmatrix, ids: Sequence[str], *,
                                  kmax: int = 10, gap_prominence: float = 1.5,
                                  min_cluster: int = DEFAULT_MIN_CLUSTER, max_depth: int = 4,
                                  reattach_dropped: bool = True, bridge_chi: float = 0.7):
    """Recursive formation, returned as `(MembraneSet, MembraneTree)`.

    The drop-in shape for anything that today calls `form_membranes`: the MembraneSet is what
    every consumer reads, and the tree rides alongside as a RETURN VALUE -- deliberately not a
    field on `NGState` and not in the snapshot, so the hierarchy stays derived and re-formable and
    no schema version has to grow to hold it. A caller that wants the hierarchy (a report, a tree
    dump) keeps it; a caller that does not simply ignores it.
    """
    tree = form_membranes_recursive(W_eff, ids, kmax=kmax, gap_prominence=gap_prominence,
                                    min_cluster=min_cluster, max_depth=max_depth)
    mset = flatten_membrane_tree(tree, W_eff, ids, reattach_dropped=reattach_dropped,
                                 bridge_chi=bridge_chi)
    return mset, tree


# --------------------------------------------------------------------------- the capped stage

def _recorded_parts(prev: List[int]) -> Optional[Tuple[Tuple[int, ...], ...]]:
    """A membrane's parts as its recorded labels group it, ordered by first member as
    `capsplit.split_membrane` orders them; None when a member has no recorded label."""
    if any(p < 0 for p in prev):
        return None
    groups: Dict[int, List[int]] = {}
    for i, p in enumerate(prev):
        groups.setdefault(p, []).append(i)
    return tuple(tuple(g) for g in sorted(groups.values(), key=lambda g: g[0]))


def apply_cap(mset: MembraneSet, W_eff: sp.spmatrix, cost_of: Mapping[str, int], cap: int, *,
              beta: float = 1.0, min_part: int = DEFAULT_MIN_CLUSTER,
              bridge_chi: float = 0.7, prev_label_of: Optional[Mapping[str, int]] = None,
              recorded: bool = False) -> MembraneSet:
    """The second consolidation stage: split every membrane whose members hold more than
    `cap` tokens (`cost_of`, each member's token count) into parts that fit (`_kernel.capsplit`).

    A membrane under the cap is carried over as it is, renumbered only. Each oversized one is
    replaced IN PLACE by its parts, in their order, and every membrane is renumbered so that
    `index == label`, the convention every consumer keys by.

    What a part's numbers mean, decided here once:

    * PERMEABILITY on the full W_eff, never on the co-session-weighted graph the split was chosen
      on. The co-session bonds are a partitioning aid, not bonds: strength, the weakened/forgotten
      lineage and every report read phi, and they must read the same graph for a split membrane
      as for any other. Computed over the bonded subgraph, the convention `form_membranes` uses.
    * CORE the member with the most bond weight inside its part (ties to the earlier member), the
      part's own centre, since the former's core is in at most one part.
    * MEMBERSHIP each member's within-part share of its bond weight, in [0, 1], the graph-affinity
      reading that is all a hard split can offer; `bridge_ids` are the members under `bridge_chi`.

    The dense `chi` no longer lines up with the membranes after a split and is dropped then.
    Returns `mset` itself when nothing is over the cap.

    `prev_label_of` (id -> label at the previous consolidation, the fold's `label_of`) seeds each
    split (`capsplit.WARM_START`): METIS re-splits only what changed. With `recorded`,
    those labels ARE this graph's split, recorded when it was made -- a restored state's read-view
    -- and each oversized membrane's parts are rebuilt from them as they were, with no split at
    all: a warm-started split depends on its history, which a restore does not replay."""
    from ._kernel import capsplit

    def volume(mb: Membrane) -> int:
        return sum(int(cost_of[nid]) for nid in mb.member_ids)

    if not any(volume(mb) > cap for mb in mset.membranes):
        return mset
    ids = list(mset.ids)
    pos = {nid: i for i, nid in enumerate(ids)}
    W = sp.csr_matrix(W_eff).astype(np.float64)
    deg = np.asarray(W.sum(axis=1)).ravel()

    # (former membrane, members of one new membrane, is it a part of a split)
    plan: List[Tuple[Membrane, List[str], bool]] = []
    splits: List[dict] = []
    for mb in mset.membranes:
        tokens = volume(mb)
        if tokens <= cap:
            plan.append((mb, list(mb.member_ids), False))
            continue
        costs = [int(cost_of[nid]) for nid in mb.member_ids]
        prev = (None if prev_label_of is None
                else [int(prev_label_of.get(nid, -1)) for nid in mb.member_ids])
        kept = _recorded_parts(prev) if (recorded and prev is not None) else None
        if kept is not None:
            result = capsplit.CapSplit(kept, tuple(i for i, c in enumerate(costs) if c > cap))
        else:
            idx = [pos[nid] for nid in mb.member_ids]
            result = capsplit.split_membrane(W[idx][:, idx], mb.member_ids, costs, cap,
                                             beta=beta, min_part=min_part, prev=prev)
        first = len(plan)
        for part in result.parts:
            plan.append((mb, [mb.member_ids[i] for i in part], True))
        splits.append({"index": mb.index, "parts": list(range(first, len(plan))),
                       "tokens": tokens,
                       "oversized": [mb.member_ids[i] for i in result.oversized]})

    labels = np.full(len(ids), -1, dtype=int)
    for s, (_, members, _) in enumerate(plan):
        labels[[pos[nid] for nid in members]] = s
    bonded_idx = np.flatnonzero(deg > 0)
    sub = W[np.ix_(bonded_idx, bonded_idx)].tocsr()
    sub_labels = labels[bonded_idx]

    membranes: List[Membrane] = []
    perm_of = _permeability_of(sub, sub_labels, [s for s, (_, _, part) in enumerate(plan) if part])
    for s, (source, members, is_part) in enumerate(plan):
        if not is_part:
            membranes.append(Membrane(index=s, member_ids=members,
                                      memberships=dict(source.memberships),
                                      permeability=source.permeability, core_id=source.core_id,
                                      bridge_ids=list(source.bridge_ids)))
            continue
        idx = np.asarray([pos[nid] for nid in members])
        inside = np.asarray(W[idx][:, idx].sum(axis=1)).ravel()
        memberships = {nid: (float(inside[k] / deg[idx[k]]) if deg[idx[k]] > 0 else 0.0)
                       for k, nid in enumerate(members)}
        core_id = members[int(np.argmax(inside))]
        membranes.append(Membrane(
            index=s, member_ids=members, memberships=memberships,
            permeability=float(perm_of[s]), core_id=core_id,
            bridge_ids=[nid for nid in members if memberships[nid] < bridge_chi]))
    return MembraneSet(ids=ids, labels=labels, membranes=membranes,
                       eigenvalues=mset.eigenvalues, chi=None, cap_splits=splits)
