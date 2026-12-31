"""Build a query envelope from injected readers, an embedder and a similarity kernel."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import (Callable, ContextManager, Iterable, List, Optional, Protocol, Tuple,
                    runtime_checkable)

from .embedder import Embedder, resolve_embedder
from .envelope import ContextEnvelope, build_context_envelope
from .evidence import EvidenceBudget, bound_envelope
from .kernel import SimilarityKernel
from .snapshot import _innermost, read_snapshot
from .stores import EngramProjectionReader, ExperienceNodeReader


@runtime_checkable
class Answerer(Protocol):
    """Answer within the optional whole-call time budget or raise."""

    def answer(self, query: str, envelope: ContextEnvelope, *,
               budget_seconds: Optional[float] = None) -> str:
        ...


#: Explicit retrieval policies; the library keeps its legacy engram default.
ENGRAM = "engram"
HYBRID = "hybrid"
POOL = "pool"
CONSTRAINT = "constraint"
RETRIEVALS = (ENGRAM, HYBRID, POOL, CONSTRAINT)


class NoMatch(RuntimeError):
    """Base class for a query without an evidence envelope."""


class EmptyQuery(NoMatch):
    """The query produced no embedding, e.g. empty or all stopwords."""


class EmptyScope(NoMatch):
    """The scope has no eligible records for the requested retrieval mode."""


class EngramVanished(NoMatch):
    """The matched engram disappeared before lookup. Retrying may resolve it."""


def _gather_members(search, engrams, nodes):
    """The optional merged member lookup for readers sharing a connection.

    Only when all three parties read through ONE SQL client: the merged statement replaces reads
    the engram reader and the node reader would have made, so it is exact only if they are the
    same store on the same connection -- the condition `snapshot.read_snapshot` checks before it
    promises one committed state. Duck-typed like every other capability on this path."""
    gather = getattr(search, "gather_members", None)
    db = getattr(search, "db", None)
    if gather is None or db is None:
        return None
    if getattr(engrams, "sql", None) is not db or getattr(_innermost(nodes), "sql", None) is not db:
        return None
    return gather


@dataclass
class EngramInducedQueryProcessor:
    embedder: Embedder
    kernel: SimilarityKernel
    nodes: ExperienceNodeReader
    engrams: EngramProjectionReader
    answerer: Optional[Answerer] = None
    #: An optional search override. Otherwise select by kernel on first use.
    search: Optional[object] = None
    #: Diagnostics for the most recent call.
    last_match: Optional[object] = None
    #: Per-STAGE observability, injected as a context-manager factory: `stage("embed")`,
    #: `stage("search")`, `stage("gather")`. Default `nullcontext`, so it costs one call and no
    #: import when nobody passes one.
    stage: Callable[[str], ContextManager] = field(default=lambda _label: nullcontext())
    phrases: Optional[object] = None
    #: `phrase_channels.ShadowReport` from the most recent `resolve_envelope`, when `phrases` is
    #: set. Per-request, like `last_match`.
    last_phrases: Optional[object] = None
    retrieval: str = ENGRAM
    #: `hybrid.HybridCandidates` from the most recent hybrid or pool `resolve_envelope`.
    #: Per-request.
    last_hybrid: Optional[object] = None
    #: `constraint_search.ConstraintCandidates` from the most recent constraint
    #: `resolve_envelope`: the constraints, what matched no index, and the attributed claims.
    #: Per-request.
    last_constraint: Optional[object] = None
    #: Only notes that also belong to the matched engram receive credit.
    last_credited_ids: Optional[List[str]] = None

    @classmethod
    def build(cls, *, kernel: SimilarityKernel, embedder_spec: Optional[dict] = None,
              answerer: Optional[Answerer] = None,
              stores: object) -> "EngramInducedQueryProcessor":
        """Build with caller-supplied stores exposing experience_nodes and engrams."""
        nodes, engrams = stores.experience_nodes, stores.engrams
        return cls(embedder=resolve_embedder(embedder_spec), kernel=kernel,
                   nodes=nodes, engrams=engrams, answerer=answerer)

    def _search(self):
        """S2's seam, resolved once on first use. Lazy rather than in `__post_init__` so an
        explicitly-passed `search` wins and every existing call site — which constructs this
        dataclass positionally, without one — keeps working unchanged."""
        if self.search is None:
            from .search import resolve_search
            self.search = resolve_search(self.nodes, self.engrams, self.kernel)
        return self.search

    def resolve_envelope(self, scope: str, query: str, *,
                         exclude_node_ids: Optional[Iterable[str]] = None,
                         budget: Optional[EvidenceBudget] = None,
                         asked_at=None, timezone: Optional[str] = None) -> ContextEnvelope:
        """`_resolve_envelope` (S1–S5, below), in the asker's ``timezone``: an IANA name, UTC
        when ``None``. It decides whose calendar a time in the question is (a day in New York is
        not a UTC day), and the envelope carries it so each projection states its
        reference date in it. Raises `ValueError` for a name the zone database does not know."""
        zone = None
        if timezone is not None:
            from zoneinfo import ZoneInfo
            try:
                zone = ZoneInfo(timezone)
            except (ValueError, KeyError) as e:      # ZoneInfoNotFoundError is a KeyError
                raise ValueError(f"unknown time zone {timezone!r}") from e
        envelope = self._resolve_envelope(scope, query, exclude_node_ids=exclude_node_ids,
                                          budget=budget, asked_at=asked_at, tz=zone)
        envelope.timezone = timezone
        if envelope.window is not None:
            envelope.window["timezone"] = timezone or "UTC"
        return envelope

    def _resolve_envelope(self, scope: str, query: str, *,
                          exclude_node_ids: Optional[Iterable[str]] = None,
                          budget: Optional[EvidenceBudget] = None,
                          asked_at=None, tz=None) -> ContextEnvelope:
        """S1–S5: embed the query, sim-ker match it against `scope`'s active exp-nodes,
        resolve the winner's engram, gather {engram, its ledger-only changelog +
        strength_history, its exp-nodes}, and assemble the context-envelope.

        Raises one of three `NoMatch` subclasses, never the base class — `EmptyQuery` (S1
        embedded to nothing), `EmptyScope` (no active exp-node with a usable embedding), or
        `EngramVanished` (a fold raced this read). They mean "fix the input", "normal early
        state", and "retry" respectively; branch on the class, not on the message.

        `exclude_node_ids` removes nodes from both the search pool and the evidence.
        A historical question can otherwise match itself with cosine similarity near 1.

        `budget` bounds the evidence set: the engram's members are ranked against the
        query inside the same snapshot, and `evidence.bound_envelope` keeps what fits, matched
        note first. It raises `evidence.EvidenceOverBudget` when even the matched note does not
        fit. `None` keeps every member for whole-engram retrieval.

        `asked_at` anchors relative time words ("yesterday") in phrase and constraint retrieval.

        Under `retrieval="hybrid"` the evidence set is the dense and BM25 candidates across every
        living engram's members instead of the matched engram's, read in the same snapshot and
        bounded in fused order, with no recency slot. `total_members` counts the candidates.

        Under `retrieval="constraint"` it is the union of the retained claims each literal index
        of the query attributes (`constraint_search`), in `rank_union`'s order: weighted tiers,
        with constraints that categorize narrower ones (facets) taken in turn, then ``q . x``; a
        query that matches no index raises `EmptyScope`. A time in the query that claims were
        recorded in (in ``tz``) makes it a WINDOW instead: its claims only, ranked by
        the other constraints or, with none, in coverage order, and the envelope's `window`
        says how much of it is shown. The envelope carries no engram: the constraints retrieve
        claims, so the attributed claims are all it holds."""
        if self.retrieval not in RETRIEVALS:
            raise ValueError(f"retrieval must be one of {RETRIEVALS}, not {self.retrieval!r}")
        hybrid = self.retrieval == HYBRID
        with self.stage("embed"):
            query_embedding = self.embedder.embed(query)       # S1
        if query_embedding is None:
            raise EmptyQuery(f"query {query!r} produced no embeddable tokens")
        # The query's BM25 terms: pure CPU, outside the snapshot like the embed.
        terms = None
        if hybrid or self.retrieval == POOL:
            from .hybrid import tokenize
            terms = tokenize(query)

        # Keep the candidate search and evidence reads in the same snapshot.
        search = self._search()
        constraints = None
        if self.phrases is not None:
            from .phrase_channels import query_constraints
            try:
                constraints = query_constraints(query, asked_at)
            except Exception:  # noqa: BLE001 -- a shadow must never fail a recall
                constraints = None
        with read_snapshot(self.engrams, search=search, nodes=self.nodes):
            if self.retrieval == POOL:
                return self._resolve_pool(search, scope, query, query_embedding, terms,
                                          exclude_node_ids, budget, constraints)
            if self.retrieval == CONSTRAINT:
                return self._resolve_constraint(search, scope, query, query_embedding,
                                                exclude_node_ids, budget, constraints, asked_at,
                                                tz)
            with self.stage("search"):
                match = search.top_match(                     # S2
                    scope, query_embedding, exclude_node_ids=exclude_node_ids)
            matched_node, score = match.node, match.score
            # Keep diagnostics for the most recent query.
            self.last_match = match
            if matched_node is None:
                raise EmptyScope(f"no active exp-node in scope {scope!r} carries an embedding")

            with self.stage("gather"):
                engram_id = matched_node["engram_id"]             # S3
                get_engram = getattr(self.engrams, "get_engram_without_members", None)
                engram_record = (get_engram or self.engrams.get_engram)(scope, engram_id)
                if engram_record is None:
                    raise EngramVanished(f"engram {engram_id!r} vanished between match and lookup")
                changelog, strength_history = self.engrams.ledger_data(scope, engram_id)  # S4
                gather = None if hybrid else _gather_members(search, self.engrams, self.nodes)
                if hybrid:
                    with self.stage("candidates"):
                        candidates = self._hybrid(search, scope, query_embedding, terms,
                                                  exclude_node_ids)
                    self.last_hybrid = candidates
                    member_ids = candidates.ranked_ids()
                    records = [candidates.records[n] for n in member_ids]
                    ranking = [(n, 0.0) for n in member_ids]
                elif gather is not None:
                    member_ids, records, ranked = gather(scope, engram_id, query_embedding,
                                                         exclude_node_ids=exclude_node_ids)
                    ranking = ranked if budget is not None else None
                else:
                    member_ids, records, ranking = self._gather_separately(
                        scope, engram_id, query_embedding, search, exclude_node_ids, budget)
            # Gathering members can reintroduce an excluded node, including the question
            # itself. Apply the same exclusion to the evidence as to the search pool.
            excluded = set(exclude_node_ids or ())
            by_id = {n["node_id"]: n for n in records if n.get("node_id") not in excluded}
            # `member_ids`' order, not the reader's: `read_by_ids` promises a SET, and the
            # envelope's member order is the engram's.
            experience_node_records = [by_id[nid] for nid in member_ids if nid in by_id]

            envelope = build_context_envelope(query, matched_node["node_id"], score,    # S5
                                              engram_record, changelog, strength_history,
                                              experience_node_records)
            envelope.retrieval_score = {
                "method": "engram_blend_inner_product" if hasattr(self.kernel, "alpha")
                          else "kernel_score",
                "value": float(score),
                "parameters": ({"alpha": float(self.kernel.alpha)} if hasattr(self.kernel, "alpha")
                               else {"kernel": type(self.kernel).__name__}),
            }
            if budget is not None:
                if hybrid:
                    budget = replace(budget, recent_m=0)
                envelope = bound_envelope(envelope, [node_id for node_id, _ in ranking or ()],
                                          budget)
            credited = {str(n.node_id) for n in envelope.experience_nodes}
            if hybrid:
                # Bounded by the matched engram's members, read in the same snapshot as S2.
                credited &= {str(n) for n in self.engrams.member_node_ids(scope, engram_id)}
            self.last_credited_ids = sorted(credited)
            if self.phrases is not None:
                self.last_phrases = self._observe_phrases(scope, constraints, member_ids, envelope)
        return envelope

    def _resolve_pool(self, search, scope, query, query_embedding, terms,
                      exclude_node_ids, budget, constraints):
        """Read retained claims whether or not consolidation has formed an engram.

        Rank the full pool before adding optional engram context.
        """
        candidates_fn = getattr(search, "pool_candidates", None)
        if candidates_fn is None:
            raise ValueError("retrieval='pool' needs a search with pool_candidates")
        with self.stage("search"):
            candidates = candidates_fn(scope, query_embedding, terms,
                                       exclude_node_ids=exclude_node_ids)
        self.last_hybrid = candidates
        return self._serve_candidates(scope, query, candidates, budget, constraints,
                                      f"scope {scope!r} has no retained claim matching the query")

    def _resolve_constraint(self, search, scope, query, query_embedding, exclude_node_ids,
                            budget, constraints, asked_at, tz=None):
        """The retained claims the query's literal indices attribute, served as the
        pool serves its candidates. Inside the ordinary snapshot, like `_resolve_pool`. The
        zone reaches the search only when there is one, so a search written before it still
        serves a UTC question."""
        candidates_fn = getattr(search, "constraint_candidates", None)
        if candidates_fn is None:
            raise ValueError(f"retrieval='constraint' needs a search with constraint_candidates; "
                             f"{type(search).__name__} has none")
        with self.stage("search"):
            candidates = candidates_fn(scope, query, query_embedding, asked_at=asked_at,
                                       exclude_node_ids=exclude_node_ids,
                                       **({"tz": tz} if tz is not None else {}))
        self.last_constraint = candidates
        return self._serve_candidates(
            scope, query, candidates, budget, constraints,
            f"no retained claim in scope {scope!r} matches an index of the query",
            window=getattr(candidates, "window", None), engram_context=False)

    def _serve_candidates(self, scope, query, candidates, budget, constraints, empty_message, *,
                          window=None, engram_context=True):
        """The envelope for whole-pool candidates (`pool`, `constraint`): the best candidate is
        the matched note, every candidate the evidence in ranked order, bounded with no recency
        slot. Only delivered members of the matched note's living engram are credited, and
        nothing when it has no engram.

        Pool mode includes the matched engram's summary and history where
        available. Constraint mode includes just the claims, since a summary
        may refer to additional members that did not match the constraints.

        A time ``window`` (`ConstraintCandidates.window`) rides on the envelope, set
        before the bound so the answer prompt's fixed cost includes its block, and completed
        after it with what was shown. A COVERAGE window has no matched note: its first claim is
        first only by turn, so no engram is offered as its context and nothing is credited -- a
        read of a day's record is not evidence that any of it answered a question."""
        from .search import Match
        ids = candidates.ranked_ids()
        if not ids:
            self.last_match = Match(node=None, score=float("-inf"), candidates=0)
            self.last_credited_ids = []
            raise EmptyScope(empty_message)
        matched = candidates.records[ids[0]]
        retrieval_score = candidates.score_for(ids[0])
        score = retrieval_score["value"]
        self.last_match = Match(node=matched, score=score, candidates=len(ids))
        engram_record, changelog, strengths = None, [], []
        coverage = window is not None and window.get("selection") == "coverage"
        engram_id = None if coverage else matched.get("engram_id")
        with self.stage("gather"):
            if engram_id is not None and engram_context:
                get = getattr(self.engrams, "get_engram_without_members", None)
                engram_record = (get or self.engrams.get_engram)(scope, engram_id)
                if engram_record is None:
                    raise EngramVanished(f"engram {engram_id!r} vanished between match and lookup")
                changelog, strengths = self.engrams.ledger_data(scope, engram_id)
            envelope = build_context_envelope(query, ids[0], score, engram_record,
                changelog, strengths, [candidates.records[n] for n in ids])
            envelope.retrieval_score = retrieval_score
            if window is not None:
                envelope.window = {**window, "claims_shown": len(ids), "sessions_shown": 0}
            if budget is not None:
                envelope = bound_envelope(envelope, ids, replace(budget, recent_m=0))
            if window is not None:
                from .constraint_search import session_of
                shown = [session_of(str(n.node_id)) for n in envelope.experience_nodes]
                envelope.window = {**envelope.window, "claims_shown": len(shown),
                                   "sessions_shown": len({r for r, _t, doc in shown if not doc})}
            credited = {str(n.node_id) for n in envelope.experience_nodes}
            if engram_id is not None:
                # Read even when the envelope carries no engram: the credit is unchanged, and an
                # engram a fold retired since the search has no members, so nothing is credited.
                credited &= {str(n) for n in self.engrams.member_node_ids(scope, engram_id)}
            else:
                credited = set()
            self.last_credited_ids = sorted(credited)
            if self.phrases is not None:
                self.last_phrases = self._observe_phrases(scope, constraints, ids, envelope)
        return envelope

    def _observe_phrases(self, scope, constraints, member_ids, envelope):
        """The phrase shadow's two reads. Only on the snapshot's own SQL client: a reader on
        another client would read a different committed state than the evidence it is compared
        with, so it is skipped and says why rather than measuring the wrong thing."""
        from .phrase_channels import ShadowReport, observe
        db = getattr(self.phrases, "db", None)
        if db is not None and db is not getattr(self.engrams, "sql", None):
            return ShadowReport(error="snapshot_mismatch")
        if constraints is None:
            return ShadowReport(error="constraints")
        with self.stage("phrases"):
            return observe(self.phrases, scope, constraints, member_ids=member_ids,
                           delivered_ids=[str(n.node_id) for n in envelope.experience_nodes])

    @staticmethod
    def _hybrid(search, scope, query_embedding, terms, exclude_node_ids):
        """The search's `hybrid_candidates`, or a refusal naming what is missing: a search
        without it cannot serve hybrid retrieval, and serving the engram instead would be a
        silent change of mode."""
        candidates = getattr(search, "hybrid_candidates", None)
        if candidates is None:
            raise ValueError(f"retrieval='hybrid' needs a search with hybrid_candidates; "
                             f"{type(search).__name__} has none")
        return candidates(scope, query_embedding, terms, exclude_node_ids=exclude_node_ids)

    def _gather_separately(self, scope, engram_id, query_embedding, search, exclude_node_ids,
                           budget):
        """S4's three reads, one statement each: any reader without the merged statement."""
        member_ids = self.engrams.member_node_ids(scope, engram_id)
        # Ranked HERE, under the same snapshot, so the members it ranks are the members
        # just listed. Only when bounding: an unbounded envelope keeps them all anyway.
        rank = getattr(search, "rank_members", None)
        ranking = (rank(scope, engram_id, query_embedding,
                        exclude_node_ids=exclude_node_ids)
                   if budget is not None and rank is not None else None)
        # Prefer a direct member lookup when the reader supports it.
        by_ids = getattr(self.nodes, "read_by_ids", None)
        records = (by_ids(scope, member_ids) if by_ids is not None
                   else self.nodes.read_all(scope))
        return member_ids, records, ranking

    def process(self, scope: str, query: str, *,
                exclude_node_ids: Optional[Iterable[str]] = None) -> Tuple[str, ContextEnvelope]:
        """S1–S6 end to end. Requires an `Answerer` (S6 has no default implementation)."""
        if self.answerer is None:
            raise ValueError("process() needs an Answerer — pass one to build() or __init__")
        envelope = self.resolve_envelope(scope, query, exclude_node_ids=exclude_node_ids)
        return self.answerer.answer(query, envelope), envelope
