"""Capsplit — the second consolidation stage's partitioner.

The membrane former cannot split a smooth semantic continuum: no eigengap is prominent, so one
membrane absorbs it, and one engram is synthesized from more claim text than a summary can carry.
This module splits ONE such membrane into parts whose claim text fits a token cap, keeping as much
bond weight inside the parts as it can (equivalently, the least cut weight: the total weight of
the cut-set, the bonds between different parts). METIS proposes a partition, then single-move
refinement adjusts it.

Two kinds of bond count toward the cut weight:

* `w`, the membrane's own effective bonds (W_eff restricted to its members).
* Co-session bonds `C`, built from the node ids alone. Two claims from the same trajectory bond
  with exp(-|dseq| / 24), seq being the midpoint of the claim's turn range: claims a few turns
  apart are usually about the same work, which cosine similarity on trajectories sees poorly.
  Two claims from the same part of a document bond with exp(-|dchunk| / 1), and two from
  different parts with exp(-d), d being the chunks from the earlier claim to the end of its part,
  plus |dpart| / 1, plus the chunks from the start of the later claim's part to it: the last chunk
  of one part and the first of the next are one step apart, like adjacent chunks, and a claim
  bonds no more strongly to another part than to its own. A document without parts is one part.
  Bonds under 0.05 are dropped. An id of any other shape gets none. Using chunk distance
  within a part avoids making a single-part document one fully connected clique.

The cut (the partition into parts) is chosen on W' = w + beta * mean(w) * C, so beta = 1 makes a
co-session bond worth one average semantic bond. beta = 0 is the semantic graph alone.

Contract
--------
Input : `w`      -- (n x n) symmetric non-negative sparse bonds over the membrane's members.
        `ids`    -- the members' node ids, in the same order (co-session bonds are read off them).
        `costs`  -- each member's token count, positive ints.
        `cap`    -- the most tokens a part may hold.
Output: `split_membrane(...)` -> `CapSplit(parts, oversized)`. `parts` lists member indices; every
        part's cost is <= cap except a part that is one claim over the cap on its own, and those
        claims are listed in `oversized`. Parts are ordered by their first member's index, and the
        members within a part ascend.
Pure  : deterministic given the inputs and the pinned pymetis (fixed seed, fixed visiting order,
        no hashing of unordered sets); no I/O or global state.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

#: The fraction of the cap METIS aims each part at. Its own balance tolerance (3%) then keeps
#: almost every part under the cap before repair has anything to do.
TARGET_FILL = 0.92
#: Co-session decay constants: turns within a trajectory, chunks within a document part, parts
#: within a document.
TURN_TAU = 24.0
CHUNK_TAU = 1.0
PART_TAU = 1.0
#: Co-session bonds weaker than this are not built.
MIN_COSESSION = 0.05
#: METIS takes integer edge weights. The mean bond maps to this, and no bond maps below 1.
EDGE_SCALE = 1000.0
METIS_SEED = 0
MAX_REFINE_PASSES = 50
#: A move must lower the cut weight by more than this to count: refinement stops on float noise.
_GAIN_EPS = 1e-12
#: Keep each claim's per-part link sums from one `refine` visit to the next, recomputing them only
#: after a neighbour moved. A claim's links are a function of its neighbours' labels
#: alone, rebuilt by the same loop in the same neighbour order, so every comparison sees the same
#: floats and the split is identical; recomputing all of them on every pass was 1.5 s of a 20k-claim
#: capped genesis. Needs a structurally symmetric graph (so a move can find who watches it); any
#: other graph, and False, recompute every visit as before.
REFINE_CACHE = True
#: Warm-start from the previous consolidation's parts. A small graph change can
#: yield a very different METIS partition. Re-split only unassigned members, the
#: previous part each of them bonds to most, and any part over the cap. Repair,
#: refinement and absorption still run over the entire membrane. Seeding from
#: persisted labels keeps the result deterministic for a given history.
WARM_START = True
#: A seeded split needs previous parts for at least this share of the members; a membrane that
#: is mostly new is split from scratch.
WARM_MIN = 0.5

#: `{src}:{sid}:doc:{key}:p{part}:{chunk}#{k}`, or without `p{part}:` for a document that has no
#: parts. Keys are sanitized to `[A-Za-z0-9._-]`, so never `:`.
_DOC = re.compile(r"^(?P<group>.+?:doc:[^:]+):(?:p(?P<part>\d+):)?(?P<chunk>\d+)#\d+$")
#: `{src}:{sid}:{lo}-{hi}#{k}`. A subagent run's sid carries `/agent-…`, so it is its own trajectory.
_TURN = re.compile(r"^(?P<group>.+):(?P<lo>\d+)-(?P<hi>\d+)#\d+$")


def partitioner_tag() -> str:
    """The partitioner build: `pymetis-<version>-<system>-<machine>`, lower-cased.

    The same graph and seed partition differently on different builds of the same pymetis (the
    golden test in `tests/test_capsplit.py` pins one result per build). Callers
    can compare these tags to detect incompatible checkpoint environments."""
    import platform
    from importlib.metadata import version
    return f"pymetis-{version('pymetis')}-{platform.system()}-{platform.machine()}".lower()


@dataclass(frozen=True)
class CapSplit:
    parts: Tuple[Tuple[int, ...], ...]
    oversized: Tuple[int, ...] = ()


class Position(NamedTuple):
    """Where a claim sits in its trajectory or document. Two claims of one group are
    `|dseq| / seq_tau` apart when they share a part and, otherwise, `|dpart| / part_tau` plus
    each one's `seq` distance, over `seq_tau`, to the boundary between their parts."""
    group: str
    part: float
    seq: float
    part_tau: float
    seq_tau: float


def cosession_key(node_id: str) -> Optional[Position]:
    """The position of an id this module can place, else None. A trajectory is one part, placed
    by its turn range's midpoint; a document claim is placed by its part, then its chunk."""
    m = _DOC.match(node_id)
    if m:
        part = m.group("part")
        return Position(m.group("group"), float(part) if part is not None else 0.0,
                        float(m.group("chunk")), PART_TAU, CHUNK_TAU)
    m = _TURN.match(node_id)
    if m:
        return Position(m.group("group"), 0.0, (int(m.group("lo")) + int(m.group("hi"))) / 2.0,
                        TURN_TAU, TURN_TAU)
    return None


def cosession_bonds(ids: Sequence[str]) -> sp.csr_matrix:
    """C over `ids`: symmetric, zero diagonal, every entry >= MIN_COSESSION. Each group's members
    are sorted by (part, seq) and paired only inside the window where the bond can still reach
    the floor: along their own part by seq, then across the part boundaries (see the module
    docstring). A long trajectory or a long document, in one part or many, costs its window, not
    its square."""
    n = len(ids)
    groups: Dict[str, List[Tuple[float, float, int]]] = {}
    tau_of: Dict[str, Tuple[float, float]] = {}
    for i, node_id in enumerate(ids):
        pos = cosession_key(node_id)
        if pos is None:
            continue
        groups.setdefault(pos.group, []).append((pos.part, pos.seq, i))
        tau_of[pos.group] = (pos.part_tau, pos.seq_tau)
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []

    def bond(i: int, j: int, c: float) -> None:
        if c >= MIN_COSESSION:
            rows.extend((i, j))
            cols.extend((j, i))
            vals.extend((c, c))

    floor = math.log(1.0 / MIN_COSESSION)
    for group in sorted(groups):
        members = sorted(groups[group])
        part_tau, seq_tau = tau_of[group]
        # next_part[a]: the first member after a's part (members are sorted by part first).
        next_part = [len(members)] * len(members)
        for a in range(len(members) - 2, -1, -1):
            next_part[a] = a + 1 if members[a + 1][0] != members[a][0] else next_part[a + 1]
        for a, (part_a, seq_a, i) in enumerate(members):
            for b in range(a + 1, next_part[a]):
                gap = members[b][1] - seq_a
                if gap > seq_tau * floor:
                    break
                bond(i, members[b][2], math.exp(-gap / seq_tau))
            # Across parts, the distance runs through the boundary: a's chunks to the end of its
            # part, the parts crossed, then the chunks from the start of b's part. Each term only
            # grows, so a part whose first claim is past the floor ends the scan.
            tail = (members[next_part[a] - 1][1] - seq_a) / seq_tau
            start = next_part[a]
            while start < len(members):
                base = tail + (members[start][0] - part_a) / part_tau
                if base > floor:
                    break
                first_seq = members[start][1]
                for b in range(start, next_part[start]):
                    gap = base + (members[b][1] - first_seq) / seq_tau
                    if gap > floor:
                        break
                    bond(i, members[b][2], math.exp(-gap))
                start = next_part[start]
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


def _clean(w) -> sp.csr_matrix:
    """`w` as a symmetric CSR with no diagonal and no stored zeros."""
    w = sp.csr_matrix(w, dtype=np.float64)
    w = ((w + w.T) * 0.5).tocsr()
    w.setdiag(0.0)
    w.eliminate_zeros()
    w.sort_indices()
    return w


def bonded(w, ids: Sequence[str], beta: float) -> sp.csr_matrix:
    """W' = w + beta * mean(w's bonds) * C. The mean is the membrane's own, so the co-session
    term is on the scale of the bonds it is added to."""
    w = _clean(w)
    if beta <= 0 or w.nnz == 0:
        return w
    out = (w + (beta * float(w.data.mean())) * cosession_bonds(ids)).tocsr()
    out.sort_indices()
    return out


def cut_weight(w, parts: Sequence[Sequence[int]]) -> float:
    """The cut weight: total weight of the cut-set, the bonds between different parts (each
    counted once)."""
    w = _clean(w)
    lab = np.full(w.shape[0], -1, dtype=np.int64)
    for p, members in enumerate(parts):
        lab[list(members)] = p
    coo = sp.triu(w, 1).tocoo()
    return float(coo.data[lab[coo.row] != lab[coo.col]].sum())


def _structurally_symmetric(w: sp.csr_matrix) -> bool:
    """Whether u is stored in v's row exactly when v is stored in u's: then the claims whose links
    a move of v changes are v's own neighbours."""
    pattern = sp.csr_matrix((np.ones(w.nnz, dtype=np.int8), w.indices, w.indptr), shape=w.shape)
    return (pattern != pattern.T).nnz == 0


def _neighbours(w: sp.csr_matrix) -> List[List[Tuple[int, float]]]:
    return [list(zip(w.indices[w.indptr[i]:w.indptr[i + 1]].tolist(),
                     w.data[w.indptr[i]:w.indptr[i + 1]].tolist())) for i in range(w.shape[0])]


def _links(v: int, nbrs, lab: np.ndarray) -> Dict[int, float]:
    """v's bond weight to each part it touches, summed in neighbour order."""
    out: Dict[int, float] = {}
    for u, weight in nbrs[v]:
        q = int(lab[u])
        out[q] = out.get(q, 0.0) + weight
    return out


def _metis(w: sp.csr_matrix, cost: np.ndarray, k: int, seed: int) -> np.ndarray:
    import pymetis
    scale = EDGE_SCALE / float(w.data.mean())
    eweights = np.maximum(1, np.rint(w.data * scale)).astype(np.int64)
    adjacency = pymetis.CSRAdjacency(adj_starts=w.indptr.tolist(), adjacent=w.indices.tolist())
    _, part = pymetis.part_graph(k, adjacency=adjacency, vweights=cost.tolist(),
                                 eweights=eweights.tolist(), options=pymetis.Options(seed=seed))
    return np.asarray(part, dtype=np.int64)


def _pack(cost: np.ndarray, cap: int) -> np.ndarray:
    """Next-fit in index order: the split when there are no bonds, so no cut weight to lower."""
    lab = np.zeros(len(cost), dtype=np.int64)
    part, total = 0, 0
    for i, c in enumerate(cost.tolist()):
        if total and total + c > cap:
            part, total = part + 1, 0
        lab[i] = part
        total += c
    return lab


def _compact(lab: np.ndarray) -> np.ndarray:
    """Relabel parts 0..m-1 by first member, dropping empty labels."""
    order: Dict[int, int] = {}
    for q in lab.tolist():
        order.setdefault(q, len(order))
    return np.asarray([order[q] for q in lab.tolist()], dtype=np.int64)


class _Parts:
    """A labelling under construction: `lab[v]` is v's part, `tok[q]` part q's token total."""

    def __init__(self, lab: np.ndarray, cost: np.ndarray, cap: int, nbrs,
                 symmetric: bool = False) -> None:
        self.lab, self.cost, self.cap, self.nbrs = lab, cost, cap, nbrs
        self.symmetric = symmetric           # nbrs structurally symmetric: REFINE_CACHE may apply
        self.tok = np.bincount(lab, weights=cost, minlength=int(lab.max()) + 1
                               ).astype(np.int64).tolist()

    def links(self, v: int) -> Dict[int, float]:
        return _links(v, self.nbrs, self.lab)

    def fits(self, q: int, extra: int) -> bool:
        return self.tok[q] + extra <= self.cap

    def move(self, v: int, q: int) -> None:
        self.tok[int(self.lab[v])] -= int(self.cost[v])
        self.tok[q] += int(self.cost[v])
        self.lab[v] = q

    def new_part(self) -> int:
        self.tok.append(0)
        return len(self.tok) - 1

    def members(self, q: int) -> List[int]:
        return np.flatnonzero(self.lab == q).tolist()

    def repair(self) -> None:
        """While a part is over the cap, its member least bonded inside it moves to the
        best-bonded part it fits in, or starts a part of its own. A part that is one claim over
        the cap on its own is left alone."""
        p = 0
        while p < len(self.tok):
            while self.tok[p] > self.cap:
                members = self.members(p)
                if len(members) <= 1:
                    break
                v = min(members, key=lambda v: (self.links(v).get(p, 0.0), v))
                links = self.links(v)
                fits = [q for q in sorted(links) if q != p and self.fits(q, int(self.cost[v]))]
                self.move(v, max(fits, key=lambda q: (links[q], -q)) if fits else self.new_part())
            p += 1

    def refine(self, max_passes: int) -> None:
        """Single moves that strictly lower the cut weight: claims are visited in index order, and
        each moves to the part it gains most by joining when that part has room. Every move lowers
        the cut weight, so it never rises. Stops after a pass with no move, or after `max_passes`.
        With REFINE_CACHE on a symmetric graph a claim's links are reused until it or a neighbour
        moves; the decisions, and so the split, are the same as recomputing them every visit."""
        cache = [None] * len(self.lab) if (REFINE_CACHE and self.symmetric) else None
        for _ in range(max_passes):
            moved = 0
            for v in range(len(self.lab)):
                a = int(self.lab[v])
                if cache is None:
                    links = self.links(v)
                else:
                    links = cache[v]
                    if links is None:
                        links = cache[v] = self.links(v)
                here = links.get(a, 0.0)
                best, gain = None, _GAIN_EPS
                for b in sorted(links):
                    if b != a and self.fits(b, int(self.cost[v])) and links[b] - here > gain:
                        best, gain = b, links[b] - here
                if best is not None:
                    self.move(v, best)
                    moved += 1
                    if cache is not None:
                        cache[v] = None                  # a self-bond would read its own label
                        for u, _weight in self.nbrs[v]:
                            cache[u] = None
            if not moved:
                return

    def absorb_small(self, floor: int) -> None:
        """A part under `floor` members merges into the sibling it is most bonded to, when the
        two fit together. An oversized claim fits nowhere and stays alone."""
        merged = True
        while merged:
            merged = False
            sizes = np.bincount(self.lab, minlength=len(self.tok))
            for p in range(len(self.tok)):
                if not 0 < sizes[p] < floor:
                    continue
                links: Dict[int, float] = {}
                for v in self.members(p):
                    for q, weight in self.links(v).items():
                        if q != p:
                            links[q] = links.get(q, 0.0) + weight
                fits = [q for q in sorted(links) if self.fits(q, self.tok[p])]
                if fits:
                    q = max(fits, key=lambda q: (links[q], -q))
                    for v in self.members(p):
                        self.move(v, q)
                    merged = True
                    break

    def parts(self) -> Tuple[Tuple[int, ...], ...]:
        groups: Dict[int, List[int]] = {}
        for v, q in enumerate(self.lab.tolist()):
            groups.setdefault(q, []).append(v)
        return tuple(tuple(m) for m in sorted(groups.values(), key=lambda m: m[0]))


def _seeded_labels(wp: sp.csr_matrix, cost: np.ndarray, cap: int, prev: np.ndarray,
                   seed: int) -> np.ndarray:
    """Initial labels for a warm-started split (`WARM_START`): the previous parts, with METIS run
    only on the dirty region -- members with no previous part (`prev` < 0), the previous part each
    of those bonds to most (ties to the lower previous label), and any previous part now over the
    cap. Labels need not be compact; the caller compacts them."""
    n = len(cost)
    lab = np.full(n, -1, dtype=np.int64)
    remap: Dict[int, int] = {}
    for i, p in enumerate(prev.tolist()):
        if p >= 0:
            lab[i] = remap.setdefault(p, len(remap))
    previous_labels = list(remap)  # compact label -> original label, for strongest-part ties
    seeded = lab >= 0
    tok = np.bincount(lab[seeded], weights=cost[seeded], minlength=len(remap))
    dirty_parts = set(np.flatnonzero(tok > cap).tolist())
    indptr, indices, data = wp.indptr, wp.indices, wp.data
    for v in np.flatnonzero(~seeded).tolist():
        links: Dict[int, float] = {}
        for u, weight in zip(indices[indptr[v]:indptr[v + 1]].tolist(),
                             data[indptr[v]:indptr[v + 1]].tolist()):
            q = int(lab[u])
            if q >= 0:
                links[q] = links.get(q, 0.0) + weight
        if links:
            dirty_parts.add(max(links, key=lambda q: (links[q], -previous_labels[q])))
    dirty = np.flatnonzero(~seeded | np.isin(lab, sorted(dirty_parts)))
    if dirty.size:
        dcost = cost[dirty]
        nxt = len(remap)
        if int(dcost.sum()) <= cap:
            lab[dirty] = nxt
        else:
            sub = wp[dirty][:, dirty].tocsr()
            k = min(dirty.size, math.ceil(int(dcost.sum()) / (TARGET_FILL * cap)))
            part = _metis(sub, dcost, k, seed) if sub.nnz else _pack(dcost, cap)
            lab[dirty] = nxt + part
    return lab


def split_membrane(w, ids: Sequence[str], costs: Sequence[int], cap: int, *, beta: float = 1.0,
                   min_part: int = 2, seed: int = METIS_SEED,
                   max_passes: int = MAX_REFINE_PASSES,
                   prev: Optional[Sequence[int]] = None) -> CapSplit:
    """Split one membrane under `cap` (see the module contract): METIS k-way on W' with token
    counts as vertex weights, then repair, refinement and small-part absorption.

    `prev` is each member's part at the previous consolidation (any integer label, -1 for none).
    With `WARM_START` and labels on at least `WARM_MIN` of the members, METIS runs only on the
    dirty region and the other previous parts are kept (`_seeded_labels`)."""
    n = len(ids)
    cost = np.asarray(list(costs), dtype=np.int64)
    if len(cost) != n or getattr(w, "shape", None) != (n, n):
        raise ValueError(f"w is {getattr(w, 'shape', None)} for {n} ids and {len(cost)} costs")
    if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 1:
        raise ValueError(f"cap must be a positive int, got {cap!r}")
    if n and int(cost.min()) < 1:
        raise ValueError("every cost must be a positive token count")
    if n == 0:
        return CapSplit(())
    if int(cost.sum()) <= cap:
        return CapSplit((tuple(range(n)),))

    wp = bonded(w, ids, beta)
    seeds = None if prev is None else np.asarray(list(prev), dtype=np.int64)
    if seeds is not None and seeds.shape != (n,):
        raise ValueError(f"prev has {seeds.size} labels for {n} members")
    if WARM_START and seeds is not None and int((seeds >= 0).sum()) >= WARM_MIN * n:
        lab = _seeded_labels(wp, cost, int(cap), seeds, seed)
    else:
        k = min(n, math.ceil(int(cost.sum()) / (TARGET_FILL * cap)))
        lab = _metis(wp, cost, k, seed) if wp.nnz else _pack(cost, cap)
    # A claim over the cap on its own can share a part with nothing: it leaves first.
    oversized = tuple(int(i) for i in np.flatnonzero(cost > cap))
    next_label = int(lab.max()) + 1
    for v in oversized:
        lab[v] = next_label
        next_label += 1
    state = _Parts(_compact(lab), cost, int(cap), _neighbours(wp),
                   symmetric=_structurally_symmetric(wp))
    state.repair()
    state.refine(max_passes)
    state.absorb_small(max(2, int(min_part)))
    return CapSplit(state.parts(), oversized)
