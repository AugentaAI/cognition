"""In-process search over the members of living engrams.

For a unit query q, node x and engram centroid c, the blend score is
q · (alpha*x + (1-alpha)*c). This permits a single matrix multiplication
per query. The blended vectors are not normalized, so use an inner product.
Kernels without an alpha parameter use the reference scoring loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import (Iterable, List, NamedTuple, Optional, Protocol, Sequence, Tuple,
                    runtime_checkable)

import numpy as np

from .kernel import SimilarityKernel, best_match, engram_centroids
from .retrieval_generation import generation_of
from .stores import EngramProjectionReader, ExperienceNodeReader, active_experience_nodes

#: The field a store holds the precomputed blend in. Named here so the writer, the index policy
#: and the query cannot disagree about it in three places.
BLEND_FIELD = "blend"


def blended_vector(node_embedding, centroid, alpha: float) -> np.ndarray:
    """``y_i = alpha*x_i + (1-alpha)*c_i`` — the single vector whose dot with the query IS the
    sim-ker score. See the module docstring for the derivation and for why the result is
    deliberately NOT renormalized: rescaling it would change the ranking it exists to preserve.
    """
    x = np.asarray(node_embedding, dtype=np.float64)
    c = np.asarray(centroid, dtype=np.float64)
    return alpha * x + (1.0 - alpha) * c


def blend_matrix(nodes: Sequence[dict], alpha: float) -> Tuple[np.ndarray, List[dict]]:
    """``(Y, kept)`` — one row of ``Y`` per scorable node, aligned with ``kept``.

    Skips the same candidates ``best_match`` skips (no embedding, or an engram with no centroid),
    so the two agree on WHICH nodes are in play as well as on how they rank.
    """
    centroids = engram_centroids(nodes)
    rows, kept = [], []
    for node in nodes:
        embedding, engram_id = node.get("embedding"), node.get("engram_id")
        if not embedding or engram_id not in centroids:
            continue
        rows.append(blended_vector(embedding, centroids[engram_id], alpha))
        kept.append(node)
    if not rows:
        return np.zeros((0, 0)), []
    return np.vstack(rows), kept


class Match(NamedTuple):
    """The winning node and its score. Counts are None when unavailable."""

    node: Optional[dict]
    score: float
    candidates: Optional[int] = None
    living_engrams: Optional[int] = None


NO_MATCH = Match(node=None, score=float("-inf"))


class DimensionMismatch(ValueError):
    """The query and corpus embeddings have different dimensions."""


def dimension_mismatch(scope: str, query_dim: int, corpus_dim: int) -> "DimensionMismatch":
    return DimensionMismatch(
        f"query embedding is {query_dim}-d but scope {scope!r} is embedded at "
        f"{corpus_dim}-d — the query embedder and the corpus embedder are not the same "
        f"model. Set EIQP_EMBEDDER to the kind the corpus was written with.")


@runtime_checkable
class CandidateSearch(Protocol):
    """S2 in one call: the scope's best-matching active exp-node, and its score.

    A search MAY also offer ``rank_members(scope, engram_id, query_embedding, *,
    exclude_node_ids=None) -> List[Tuple[node_id, score]]``: one engram's scorable members, best
    first, ties broken on ``node_id``. ``evidence.bound_envelope`` uses it to choose which notes
    fit a budget. It is optional rather than part of this protocol so a third-party
    search keeps working; without it the processor ranks members in engram order.

    It MAY also offer ``hybrid_candidates(scope, query_embedding, terms, *, dense_k=None,
    lexical_k=None, exclude_node_ids=None) -> hybrid.HybridCandidates``: the dense and BM25 top-k
    over every living engram's members, which ``processor.resolve_envelope`` serves in place of
    the matched engram's members when its ``retrieval`` is ``"hybrid"``. Every search
    in this package has it.

    ``pool_candidates`` has that same signature but ranks every physically retained
    claim, independent of living membership. Returned records may carry an actual
    living ``engram_id`` as optional context; absence never invents consolidation.

    ``constraint_candidates(scope, query, query_embedding, *, asked_at=None,
    exclude_node_ids=None) -> constraint_search.ConstraintCandidates`` admits the same pool and
    narrows it to the claims the query's literal indices attribute, each with the constraints it
    satisfies, for ``retrieval`` ``"constraint"``. Every search in this package has it.
    """

    def top_match(self, scope: str, query_embedding: np.ndarray, *,
                  exclude_node_ids: Optional[Iterable[str]] = None) -> Match:
        """The best-matching record (tagged with its ``engram_id``) plus pool sizes, or
        ``NO_MATCH`` when the scope holds no scorable candidate. The record must carry everything
        S4 needs from an exp-node, because a store-side implementation is the only thing that
        read it."""
        ...


def rank_by_dot(nodes: Sequence[dict], engram_id: str, query_embedding, scope: str
                ) -> List[Tuple[str, float]]:
    """``(node_id, q . x_i)`` for `nodes` in `engram_id` that carry an embedding, best first and
    ties broken on ``node_id``. Inside one
    engram this IS the sim-ker order (see ``evidence``), so no alpha is involved."""
    members = [n for n in nodes if n.get("engram_id") == engram_id and n.get("embedding")]
    if not members:
        return []
    q = np.asarray(query_embedding, dtype=np.float64)
    X = np.vstack([np.asarray(n["embedding"], dtype=np.float64) for n in members])
    if X.shape[1] != q.shape[0]:
        raise dimension_mismatch(scope, int(q.shape[0]), int(X.shape[1]))
    scores = X @ q
    ranked = [(str(n["node_id"]), float(s)) for n, s in zip(members, scores)]
    ranked.sort(key=lambda pair: (-pair[1], pair[0]))
    return ranked


@dataclass
class InProcessSearch:
    """Vectorized scoring with a cache keyed by scope and reader generation.

    Requests with exclusions bypass the cache to keep their results isolated."""

    nodes: ExperienceNodeReader
    engrams: EngramProjectionReader
    alpha: float
    _memo: dict = field(default_factory=dict, repr=False)

    def _build(self, scope: str, exclude_node_ids=None):
        """`(Y, kept, living)` for one scope. `living` is captured HERE, from the same read that
        built the pool, because it is the only place both are known at once."""
        living = len(self.engrams.living_engram_ids(scope))
        pool = active_experience_nodes(scope, self.nodes, self.engrams,
                                       exclude_node_ids=exclude_node_ids)
        Y, kept = blend_matrix(pool, self.alpha)
        return Y, kept, living

    def _blend(self, scope: str):
        generation = generation_of(self.nodes, scope)
        if generation is not None:
            hit = self._memo.get(scope)
            if hit is not None and hit[0] == generation:
                return hit[1], hit[2], hit[3]
        Y, kept, living = self._build(scope)
        if generation is not None:
            # Re-read the generation AFTER building: if the pool was re-hydrated while we were
            # building, the token we started with no longer describes what we built. Storing it
            # anyway would pin a stale matrix under a fresh-looking key.
            if generation_of(self.nodes, scope) == generation:
                self._memo[scope] = (generation, Y, kept, living)
        return Y, kept, living

    def top_match(self, scope: str, query_embedding: np.ndarray, *,
                  exclude_node_ids: Optional[Iterable[str]] = None) -> Match:
        excluded = set(exclude_node_ids or ())
        if excluded:
            Y, kept, living = self._build(scope, exclude_node_ids=excluded)
        else:
            Y, kept, living = self._blend(scope)
        if not kept:
            # `candidates=0` rather than None: an in-process search DID look and found nothing,
            # which is a measurement. Only a search that cannot count reports None.
            return Match(node=None, score=float("-inf"), candidates=0, living_engrams=living)
        q = np.asarray(query_embedding, dtype=np.float64)
        if Y.shape[1] != q.shape[0]:
            raise dimension_mismatch(scope, int(q.shape[0]), int(Y.shape[1]))
        scores = Y @ q
        j = int(np.argmax(scores))
        return Match(node=kept[j], score=float(scores[j]), candidates=len(kept),
                     living_engrams=living)

    def rank_members(self, scope: str, engram_id: str, query_embedding: np.ndarray, *,
                     exclude_node_ids: Optional[Iterable[str]] = None) -> List[Tuple[str, float]]:
        """One engram's scorable members by ``q . x_i``, best first. Reads the same memoized pool
        ``top_match`` uses, so it costs one small matvec rather than another walk."""
        excluded = set(exclude_node_ids or ())
        if excluded:
            _Y, kept, _living = self._build(scope, exclude_node_ids=excluded)
        else:
            _Y, kept, _living = self._blend(scope)
        return rank_by_dot(kept, engram_id, query_embedding, scope)

    def pool_candidates(self, scope: str, query_embedding, terms, *,
                        dense_k: Optional[int] = None, lexical_k: Optional[int] = None,
                        exclude_node_ids: Optional[Iterable[str]] = None):
        return _pool_in_process(self.nodes, self.engrams, scope, query_embedding, terms,
                                dense_k, lexical_k, exclude_node_ids)

    def constraint_candidates(self, scope: str, query: str, query_embedding, *, asked_at=None,
                              tz=None, exclude_node_ids: Optional[Iterable[str]] = None):
        """The retained claims the query's literal indices attribute, or its time
        window's in ``tz``."""
        return _constraints_in_process(self.nodes, self.engrams, scope, query, query_embedding,
                                       asked_at, exclude_node_ids, tz)

    def hybrid_candidates(self, scope: str, query_embedding, terms, *,
                          dense_k: Optional[int] = None, lexical_k: Optional[int] = None,
                          exclude_node_ids: Optional[Iterable[str]] = None):
        """`hybrid.in_process` over every living engram's members -- S2's pool, each node once."""
        return _hybrid_in_process(self.nodes, self.engrams, scope, query_embedding, terms,
                                  dense_k, lexical_k, exclude_node_ids)


def _hybrid_in_process(nodes, engrams, scope, query_embedding, terms, dense_k, lexical_k,
                       exclude_node_ids):
    """Fuse dense and lexical matches over the living engrams’ members."""
    from . import hybrid
    living = {n["node_id"] for n in active_experience_nodes(scope, nodes, engrams)}
    return hybrid.in_process(
        [r for r in nodes.read_all(scope) if r["node_id"] in living], query_embedding, terms,
        dense_k=hybrid.DENSE_K if dense_k is None else dense_k,
        lexical_k=hybrid.LEXICAL_K if lexical_k is None else lexical_k,
        exclude_node_ids=exclude_node_ids,
        on_dimension_mismatch=lambda q, c: dimension_mismatch(scope, q, c))


def _pool_in_process(nodes, engrams, scope, query_embedding, terms, dense_k, lexical_k,
                     exclude_node_ids):
    """Every retained claim, independent of consolidation or engram forgetting."""
    from . import hybrid
    candidates = hybrid.in_process(
        nodes.read_all(scope), query_embedding, terms,
        dense_k=hybrid.DENSE_K if dense_k is None else dense_k,
        lexical_k=hybrid.LEXICAL_K if lexical_k is None else lexical_k,
        exclude_node_ids=exclude_node_ids,
        on_dimension_mismatch=lambda q, c: dimension_mismatch(scope, q, c))
    for record in candidates.records.values():
        record.pop("engram_id", None)
    # An actual living engram is optional context, not admission to the pool.
    memberships = getattr(engrams, "living_members", None)
    living = (memberships(scope) if memberships is not None else {
        eid: engrams.member_node_ids(scope, eid) for eid in engrams.living_engram_ids(scope)})
    for eid in sorted(living):
        for nid in living[eid]:
            if nid in candidates.records:
                candidates.records[nid].setdefault("engram_id", eid)
    return candidates


def _constraints_in_process(nodes, engrams, scope, query, query_embedding, asked_at,
                            exclude_node_ids, tz=None):
    """In-process constraint candidates (`constraint_search.LocalLiteralIndex`): every
    retained claim, as the pool admits them, with a living engram as optional context."""
    from .constraint_search import LocalLiteralIndex, literal_candidates
    index = LocalLiteralIndex(nodes, engrams,
                              on_dimension_mismatch=lambda q, c: dimension_mismatch(scope, q, c))
    with index.prepared(scope):
        return literal_candidates(index, scope, query, query_embedding, asked_at=asked_at, tz=tz,
                                  exclude_node_ids=exclude_node_ids)


@dataclass
class KernelSearch:
    """Reference search for arbitrary similarity kernels."""

    nodes: ExperienceNodeReader
    engrams: EngramProjectionReader
    kernel: SimilarityKernel

    def top_match(self, scope: str, query_embedding: np.ndarray, *,
                  exclude_node_ids: Optional[Iterable[str]] = None) -> Match:
        living = len(self.engrams.living_engram_ids(scope))
        pool = active_experience_nodes(scope, self.nodes, self.engrams,
                                       exclude_node_ids=exclude_node_ids)
        node, score = best_match(query_embedding, pool, self.kernel)
        # Counted the same way `blend_matrix` keeps rows, so the two report the same pool.
        scorable = sum(1 for n in pool if n.get("embedding") and n.get("engram_id"))
        return Match(node=node, score=score, candidates=scorable, living_engrams=living)

    def rank_members(self, scope: str, engram_id: str, query_embedding: np.ndarray, *,
                     exclude_node_ids: Optional[Iterable[str]] = None) -> List[Tuple[str, float]]:
        """One engram's members by THIS kernel's score, best first, ties on ``node_id``. The
        kernel is honoured rather than assumed to be the alpha blend, which is the reason this
        reference implementation exists; the centroid is the engram's own, as in ``best_match``.
        """
        pool = active_experience_nodes(scope, self.nodes, self.engrams,
                                       exclude_node_ids=exclude_node_ids)
        centroid = engram_centroids(pool).get(engram_id)
        if centroid is None:
            return []
        members = [n for n in pool if n.get("engram_id") == engram_id and n.get("embedding")]
        ranked = [(str(n["node_id"]), float(self.kernel.score(query_embedding, n["embedding"],
                                                              centroid)))
                  for n in members]
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        return ranked

    def pool_candidates(self, scope: str, query_embedding, terms, *,
                        dense_k: Optional[int] = None, lexical_k: Optional[int] = None,
                        exclude_node_ids: Optional[Iterable[str]] = None):
        return _pool_in_process(self.nodes, self.engrams, scope, query_embedding, terms,
                                dense_k, lexical_k, exclude_node_ids)

    def constraint_candidates(self, scope: str, query: str, query_embedding, *, asked_at=None,
                              tz=None, exclude_node_ids: Optional[Iterable[str]] = None):
        """The retained claims the query's literal indices attribute, or its time
        window's in ``tz``."""
        return _constraints_in_process(self.nodes, self.engrams, scope, query, query_embedding,
                                       asked_at, exclude_node_ids, tz)

    def hybrid_candidates(self, scope: str, query_embedding, terms, *,
                          dense_k: Optional[int] = None, lexical_k: Optional[int] = None,
                          exclude_node_ids: Optional[Iterable[str]] = None):
        """As `InProcessSearch.hybrid_candidates`: the dense list is ``q . x``, with no kernel."""
        return _hybrid_in_process(self.nodes, self.engrams, scope, query_embedding, terms,
                                  dense_k, lexical_k, exclude_node_ids)


def resolve_search(nodes: ExperienceNodeReader, engrams: EngramProjectionReader,
                   kernel: SimilarityKernel) -> CandidateSearch:
    """Use the vectorized blend where available and the reference loop otherwise."""
    alpha = getattr(kernel, "alpha", None)
    if alpha is None:
        return KernelSearch(nodes=nodes, engrams=engrams, kernel=kernel)
    return InProcessSearch(nodes=nodes, engrams=engrams, alpha=float(alpha))
