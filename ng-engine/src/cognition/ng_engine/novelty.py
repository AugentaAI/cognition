"""NG — the droplet/spark novelty gate for incoming exp-nodes.

Every arriving exp-node influences the engram space; novelty decides HOW (the SRIT idea made
local and interpretable):

  DROPLET  ν < τ : the vector resembles a re-experience; its arrival
           is evidence the region still matters. It is NOT admitted structurally (aliased to
           its nearest active node); instead it deposits a local droplet of heat that
           re-warms the closest exp-nodes. Redundancy is salience signal, never discarded.
  SPARK    ν ≥ τ : the node supplies novelty — it is admitted, bonded to its nearest
           semantically-positive neighbours, and injects heat proportional to its novelty
           that diffuses across the membrane it landed in (the engram may evolve).
  FOUNDER  the engram space is empty: admitted unconditionally, no bonds yet.

Novelty is the local affinity deficit ν = 1 − max_j cos(x, x_j): deterministic, cheap, and
directly interpretable ("how far is this experience from its closest existing one").
All embeddings are unit-norm (contract.py), so cosine = dot product.
Vector similarity is not factual equivalence. The optional pipeline admission guard
promotes a droplet to a spark when its text, observation time or semantic frame differs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .contract import EMBEDDING_DTYPE, as_embedding
from .interpret import NoveltyProfile


@dataclass
class NoveltyAssessment:
    """The gate's raw decision (the pipeline turns this into actions + a profile)."""
    decision: str                 # "droplet" | "spark" | "founder"
    novelty: float                # nu in [0, 2] (1 - cosine; > 1 means anti-aligned)
    nearest_pos: List[int]        # positions of nearest active nodes, best first
    nearest_sim: float            # similarity to the single nearest node
    landing_membrane: int         # label of the nearest node (-1 if unmembraned/unknown)


def assess(candidate: np.ndarray, active_emb: Optional[np.ndarray],
           labels: Optional[np.ndarray], tau: float, k_nearest: int = 3,
           sims: Optional[np.ndarray] = None) -> NoveltyAssessment:
    """Gate one candidate embedding against the active engram space.

    `sims`, when given, is the candidate's similarity to every active row (aligned to
    `active_emb`), already computed -- by the pipeline's batched gate, which multiplies a run of
    arrivals against the active set in one GEMM instead of one mat-vec each. The
    decision is then taken from those numbers exactly as from `active_emb @ candidate`."""
    if not (0.0 <= tau <= 1.0):
        raise ValueError("novelty threshold tau must lie in [0, 1]")
    if k_nearest < 1:
        raise ValueError("k_nearest must be >= 1")
    x = as_embedding(candidate)
    if x.size == 0 or not np.isfinite(x).all():
        # A NaN candidate makes every comparison False and would silently be classed 'spark'.
        raise ValueError("novelty candidate embedding must be finite and non-empty")
    if active_emb is None or len(active_emb) == 0:
        return NoveltyAssessment(decision="founder", novelty=1.0, nearest_pos=[],
                                 nearest_sim=0.0, landing_membrane=-1)
    if sims is None:
        A = np.asarray(active_emb, dtype=EMBEDDING_DTYPE)
        sims = A @ x                                # unit vectors: dot = cosine
    elif len(sims) != len(active_emb):
        raise ValueError(f"precomputed similarities cover {len(sims)} rows, "
                         f"the active space has {len(active_emb)}")
    nearest = _top_k(sims, k_nearest)
    best = float(np.clip(sims[nearest[0]], -1.0, 1.0))   # self-dot can drift >1 → ν slightly <0/>2
    nu = 1.0 - best
    landing = int(labels[nearest[0]]) if labels is not None else -1
    return NoveltyAssessment(decision=("droplet" if nu < tau else "spark"), novelty=nu,
                             nearest_pos=nearest, nearest_sim=best, landing_membrane=landing)


def _top_k(sims: np.ndarray, k: int) -> List[int]:
    """Positions of the k largest similarities, best first, ties broken by lowest position.

    Exactly what `np.argsort(-sims, kind="stable")[:k]` returns, without the O(n log n) sort --
    this runs once per arrival over every active node and profiled at 0.56s of `assess`'s 1.38s
    on a 4,833-node fold.

    `argpartition` alone is NOT a drop-in: it is unstable, so on a tie AT the k-th boundary it can
    select a different member than the stable sort would, which would change which neighbours a
    spark bonds to and therefore the graph. So the partition is used only to find the k-th largest
    VALUE, and every position that ties it is then ordered by (-sim, position) -- the same key the
    stable argsort uses. With no ties the candidate set is exactly k.
    """
    n = sims.shape[0]
    if k >= n:
        return [int(i) for i in np.argsort(-sims, kind="stable")]
    neg = -sims
    kth = np.partition(neg, k - 1)[k - 1]           # the k-th smallest of -sims
    cand = np.flatnonzero(neg <= kth)               # >= k entries; exactly k when untied
    order = np.lexsort((cand, neg[cand]))           # by -sim, then by position
    return [int(cand[i]) for i in order[:k]]


def positive_neighbors(assessment: NoveltyAssessment, candidate: np.ndarray,
                       active_emb: np.ndarray) -> List[int]:
    """Of the nearest neighbours, keep those with POSITIVE cosine — the only ones a spark may
    bond to (a bond needs positive semantic affinity; an outsider with no positive neighbour
    is admitted bond-less and founds a new region)."""
    x = as_embedding(candidate)
    return [p for p in assessment.nearest_pos if float(active_emb[p] @ x) > 0.0]


def profile(assessment: NoveltyAssessment, t_str: str, node_id: str, tau: float,
            nearest_ids: Sequence[str], heat_injected: float) -> NoveltyProfile:
    return NoveltyProfile(t=t_str, node_id=node_id, novelty=round(assessment.novelty, 4),
                          threshold=tau, decision=assessment.decision,
                          nearest_ids=list(nearest_ids),
                          nearest_sim=round(assessment.nearest_sim, 4),
                          landing_membrane=(assessment.landing_membrane
                                            if assessment.landing_membrane >= 0 else None),
                          heat_injected=round(heat_injected, 4))
