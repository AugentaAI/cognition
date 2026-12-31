"""Synthetic exp-node scenarios for NG: planted membranes with known ground truth.

Air-tight by construction: exp-nodes carry their own embeddings (PassthroughEmbedder), so
no embedding model, no network, no upstream ingress pipeline. Everything is deterministic
given the seed, and every generator returns the ground truth alongside the data so tests can
assert against planted structure.

Geometry: each planted membrane is a cluster of unit vectors around a well-separated center
(centers are built from a fixed orthonormal frame, guaranteeing between-membrane cosine
similarity << within-membrane similarity for any seed).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contract import Activation, ExpNode, as_utc

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)   # canonical scenario epoch


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def membrane_centers(k: int, dim: int) -> np.ndarray:
    """k exactly-orthogonal unit centers (rows) in R^dim (requires dim >= k). Orthogonal
    centers ⇒ between-membrane cosine ≈ 0, a maximally clean planted separation."""
    if dim < k:
        raise ValueError(f"dim={dim} must be >= k={k} for orthogonal centers")
    return np.eye(dim, dtype=np.float64)[:k]


def planted_nodes(
    n_membranes: int = 3,
    per_membrane: int = 8,
    dim: int = 24,
    spread: float = 0.18,
    seed: int = 11,
    t0: datetime = T0,
    arrival_gap_hours: float = 2.0,
    topics: Optional[Sequence[str]] = None,
) -> Tuple[List[ExpNode], Dict[str, int]]:
    """Planted scenario: `n_membranes` clusters of `per_membrane` exp-nodes each.

    Returns (nodes, ground_truth) with ground_truth[node_id] = planted membrane index.
    `spread` is the noise scale around each center: within-membrane cosine ~ 1/(1+spread^2),
    between-membrane ~ 0, so smaller spread = tighter membranes. Deterministic given `seed`.
    """
    rng = np.random.default_rng(seed)
    centers = membrane_centers(n_membranes, dim)
    topics = list(topics or [f"topic{k}" for k in range(n_membranes)])
    nodes: List[ExpNode] = []
    gt: Dict[str, int] = {}
    t = as_utc(t0)
    for k in range(n_membranes):
        for i in range(per_membrane):
            vec = _unit(centers[k] + spread * rng.standard_normal(dim))
            nid = f"m{k}n{i:02d}"
            nodes.append(ExpNode(
                node_id=nid,
                text=f"{topics[k]}: planted experience {i} of membrane {k}",
                timestamp=t,
                embedding=vec,
                members=["synthetic"],
                metadata={"planted_membrane": k, "topic": topics[k]},
            ))
            gt[nid] = k
            t = t + timedelta(hours=arrival_gap_hours)
    return nodes, gt


def planted_hierarchy_nodes(
    groups: int = 3,
    subs: int = 3,
    per_sub: int = 10,
    dim: int = 24,
    group_spread: float = 1.0,
    spread: float = 0.85,
    seed: int = 17,
    t0: datetime = T0,
    arrival_gap_hours: float = 2.0,
) -> Tuple[List[ExpNode], Dict[str, Tuple[int, int]]]:
    """Planted TWO-LEVEL scenario: `groups` super-clusters, each holding `subs` sub-clusters.

    Three cosine tiers by construction — same-sub > same-group > cross-group — which is exactly the
    structure a per-level eigengap recursion recovers as two levels and a single spectral partition
    cannot represent at all.

    Both spreads are offsets along a UNIT random direction, so each is a magnitude relative to the
    unit center rather than a per-coordinate sigma: a raw `sigma * randn(dim)` has norm
    sigma*sqrt(dim), which at dim=24 swamps the center entirely and yields no tiers at all — the
    first version of this generator did exactly that and produced one undifferentiated blob.

    THE DEFAULTS ARE MEASURED, not chosen for tidiness, because two engine behaviours constrain
    them from opposite sides:

      * ADMISSION. `novelty_tau=0.35` admits a node only while its cosine to every active node is
        below 0.65, so a tight cluster collapses into one node plus droplets and leaves nothing to
        partition. `spread=0.85` puts same-sub cosine near 0.59 — the neighbourhood `planted_nodes`
        already sits in — and `per_sub=10` is sized so each sub-cluster still clears
        `membrane_min_cluster` after absorption.
      * CONNECTEDNESS. `min_semantic=0.15` drops weaker edges, so same-group cosine must stay above
        it or each sub-cluster becomes its own component, the flat fold resolves the finest level
        directly, and a recursion has nothing left to find.

    At the defaults, measured through `replay`: 42 of 90 nodes stay active (the rest are droplets —
    the engine merging redundant experience, not the fixture failing), the cosine tiers are
    same-sub 0.59 / same-group 0.34 / cross-group 0.00, the FLAT fold finds 3 membranes (one per
    planted group) and the RECURSIVE fold 6 leaves at depth 2. Those two numbers differing is the
    whole point of the fixture; leaf purity against the planted sub-label is NOT clean here, because
    droplet absorption thins the sub-clusters unevenly — assert planted recovery on the clean
    synthetic graphs in `test_ng_membrane_recursive.py`, and use this fixture for what it proves:
    that the recursive fold runs, recurses, and refines.

    Returns (nodes, ground_truth) with ground_truth[node_id] = (group index, sub index).
    """
    rng = np.random.default_rng(seed)
    if dim < groups:
        raise ValueError(f"dim={dim} must be >= groups={groups} for orthogonal group centers")
    group_centers = membrane_centers(groups, dim)
    nodes: List[ExpNode] = []
    gt: Dict[str, Tuple[int, int]] = {}
    t = as_utc(t0)
    for g in range(groups):
        for s in range(subs):
            # One sub-center per (group, sub), offset from the group center by `group_spread` along
            # a direction drawn once — so every member of the sub shares the same second-axis offset.
            sub_center = _unit(group_centers[g]
                               + group_spread * _unit(rng.standard_normal(dim)))
            for i in range(per_sub):
                vec = _unit(sub_center + spread * _unit(rng.standard_normal(dim)))
                nid = f"g{g}s{s}n{i:02d}"
                nodes.append(ExpNode(
                    node_id=nid,
                    text=f"group{g} sub{s}: planted experience {i}",
                    timestamp=t,
                    embedding=vec,
                    members=["synthetic"],
                    metadata={"planted_group": g, "planted_sub": s,
                              "topic": f"group{g}.sub{s}"},
                ))
                gt[nid] = (g, s)
                t = t + timedelta(hours=arrival_gap_hours)
    return nodes, gt


def duplicate_of(node: ExpNode, new_id: str, timestamp, jitter: float = 0.02,
                 seed: int = 5) -> ExpNode:
    """A near-duplicate exp-node (redundant re-experience) — should DROPLET, not spark."""
    rng = np.random.default_rng(seed)
    vec = _unit(node.embedding + jitter * rng.standard_normal(node.embedding.size))
    return ExpNode(node_id=new_id, text=node.text + " (revisited)", timestamp=timestamp,
                   embedding=vec, members=["synthetic"],
                   metadata={**node.metadata, "duplicate_of": node.node_id})


def novel_in_membrane(nodes: List[ExpNode], membrane: int, gt: Dict[str, int], new_id: str,
                      timestamp, mix: float = 0.55, seed: int = 9) -> ExpNode:
    """An exp-node that lands IN a planted membrane but supplies real novelty — should SPARK.
    Built as a normalized blend: (1-mix)*membrane-center-direction + mix*fresh direction."""
    rng = np.random.default_rng(seed)
    members = [n for n in nodes if gt.get(n.node_id) == membrane]
    center = _unit(np.mean([n.embedding for n in members], axis=0))
    fresh = rng.standard_normal(center.size)
    fresh = _unit(fresh - center * float(fresh @ center))    # orthogonal novelty component
    vec = _unit((1.0 - mix) * center + mix * fresh)
    return ExpNode(node_id=new_id, text=f"novel development inside membrane {membrane}",
                   timestamp=timestamp, embedding=vec, members=["synthetic"],
                   metadata={"planted_membrane": membrane, "novel": True})


def outsider(dim: int, new_id: str, timestamp, seed: int = 13,
             avoid: Optional[np.ndarray] = None) -> ExpNode:
    """An exp-node semantically far from every planted membrane (seeds a new region)."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim)
    if avoid is not None:                                    # project away from given centers
        for c in np.atleast_2d(avoid):
            v = v - c * float(v @ c)
    return ExpNode(node_id=new_id, text="an experience unlike anything seen before",
                   timestamp=timestamp, embedding=_unit(v), members=["synthetic"],
                   metadata={"outsider": True})


def reheat_schedule(node_ids: Sequence[str], start, every_days: float, count: int,
                    weight: float = 1.0) -> List[Activation]:
    """A periodic recall schedule: re-live `node_ids` every `every_days`, `count` times."""
    start = as_utc(start)
    return [Activation(timestamp=start + timedelta(days=every_days * i),
                       node_ids=list(node_ids), weight=weight)
            for i in range(count)]


def two_membrane_graph(tight_spread: float = 0.10, loose_spread: float = 0.45,
                       per: int = 8, dim: int = 16, seed: int = 3
                       ) -> Tuple[List[ExpNode], Dict[str, int]]:
    """Two planted membranes with deliberately DIFFERENT tightness — ground truth for
    permeability/trapping ordering tests (tight membrane must trap heat better)."""
    rng = np.random.default_rng(seed)
    centers = membrane_centers(2, dim)
    nodes: List[ExpNode] = []
    gt: Dict[str, int] = {}
    t = as_utc(T0)
    for k, spread in ((0, tight_spread), (1, loose_spread)):
        for i in range(per):
            nid = f"m{k}n{i:02d}"
            nodes.append(ExpNode(node_id=nid, text=f"membrane {k} experience {i}",
                                 timestamp=t, embedding=_unit(centers[k] + spread * rng.standard_normal(dim)),
                                 metadata={"planted_membrane": k}))
            gt[nid] = k
            t = t + timedelta(hours=1)
    return nodes, gt
