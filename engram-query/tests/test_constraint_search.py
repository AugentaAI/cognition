"""Test constraint search retrieval with synthetic records."""
from __future__ import annotations

import math
import random
from datetime import datetime, timezone

import numpy as np
import pytest
from sample_readers import sample_corpus, Nodes, Engrams
from cognition.engram_query import (CONSTRAINT, DimensionMismatch, EmptyScope,
                                    EngramInducedQueryProcessor, policy_kernel, resolve_search,
                                    tokenize)
from cognition.engram_query.constraint_search import (STOPWORDS, ConstraintCandidates,
                                                      LiteralConstraint, QueryAnalysis, analyze,
                                                      hierarchy, query_terms, rank_union)
from cognition.engram_query.evidence import EvidenceBudget

DIM = 8
ASKED = datetime(2026, 10, 12, 10, 0, tzinfo=timezone.utc)
STAMP = "2026-10-04T12:00:00Z"


def _axis(i: int, wobble: float = 0.0) -> list:
    v = np.zeros(DIM)
    v[i] = 1.0
    v[(i + 1) % DIM] = wobble
    return list(v / np.linalg.norm(v))


#: node -> (engram or None, embedding, claim). The query vector is axis 0. "subspace iteration"
#: is said consecutively by c1, c5 (in no engram, not folded yet), c6 and c7 (held only by the
#: forgotten e3); c2, c3 and c4 say "iteration" or "subspace" but never the phrase. c8 carries the
#: decision model's span "need to restart"; c9 has the same words with no model phrase.
NODES = {
    "c1": ("e1", _axis(0), "Subspace iteration converges to the dominant invariant subspace."),
    "c2": ("e1", _axis(0, 0.2), "Arnoldi iteration builds an orthonormal Krylov basis."),
    "c3": ("e2", _axis(3), "The Krylov subspace is spanned by powers of the matrix."),
    "c4": ("e2", _axis(3, 0.2), "Matrix iteration is another name for the power method."),
    "c5": (None, _axis(5), "Block subspace iteration with Rayleigh-Ritz extraction."),
    "c6": ("e1", _axis(0, 0.4), "PR #42 raised the subspace iteration limit to 512 MiB."),
    "c7": ("e3", _axis(0, 0.1), "Subspace iteration notes from a forgotten engram."),
    "c8": ("e2", _axis(4), "We need to restart the drawing program before the deploy."),
    "c9": ("e2", _axis(4, 0.2), "No need to restart the drawing cache."),
}
FORGOTTEN = {"e3"}
#: The four "subspace iteration" claims, best first by q . x for q = axis 0.
PHRASE_HITS = ["c1", "c7", "c6", "c5"]


def _record(node_id: str) -> dict:
    _engram, embedding, text = NODES[node_id]
    return {"id": node_id, "node_id": node_id, "text": text, "timestamp": STAMP,
            "members": ["user"], "metadata": {}, "embedding": [float(x) for x in embedding],
            "scope": "unused"}


class FixedEmbedder:
    def __init__(self, vector):
        self.vector = np.asarray(vector, dtype=np.float32)

    def embed(self, text):
        return self.vector


@pytest.fixture
def world():
    scope, nodes, engrams = sample_corpus(NODES, _record, FORGOTTEN)
    nodes.annotate(scope, NODES)
    nodes.add_span(scope, "c8", "need to restart")
    nodes.add_span(scope, "c4", None)
    return scope, nodes, engrams


def _search(world):
    _scope, nodes, engrams = world
    return resolve_search(nodes, engrams, policy_kernel())


def _candidates(world, query, vector=None, **kwargs) -> ConstraintCandidates:
    scope, *_rest = world
    return _search(world).constraint_candidates(
        scope, query, _axis(0) if vector is None else vector, asked_at=ASKED, **kwargs)


def _described(analysis: QueryAnalysis):
    """The query's own constraints, without the sub-phrases within them."""
    return [(c.kind, c.phrase) for c in analysis.constraints if c.within is None]


def _subphrases(analysis: QueryAnalysis):
    """``(kind, sub-phrase, the phrase it is within)``."""
    value = {c.i: c.phrase for c in analysis.constraints}
    return [(c.kind, c.phrase, value[c.within]) for c in analysis.constraints
            if c.within is not None]


def _processor(nodes, engrams):
    return EngramInducedQueryProcessor(embedder=FixedEmbedder(_axis(0)), kernel=policy_kernel(),
                                       nodes=nodes, engrams=engrams, retrieval=CONSTRAINT)


# ------------------------------------------------------------------ the analysis, alone

class FakeIndex:
    """Which candidates exist, from a list of claim texts and of model spans."""

    def __init__(self, texts, spans=()):
        self.terms = [" ".join(tokenize(t)) for t in texts]
        self.spans = {" ".join(tokenize(s)) for s in spans}
        self.probes = 0

    def probe(self, scope, rules, lexical, spans):
        self.probes += 1
        found = {p for p in lexical if any(f" {p} " in f" {t} " for t in self.terms)}
        return set(), found, {s for s in spans if s in self.spans}


def test_query_terms_are_the_tokenizer_with_positions_and_chunks():
    terms = query_terms("What is subspace iteration, really? A b 7")
    assert [t.text for t in terms] == tokenize("What is subspace iteration, really? A b 7")
    assert [t.chunk for t in terms] == [0, 0, 0, 0, 1, 2]
    assert [t.position for t in terms] == list(range(6))
    assert "what" in STOPWORDS and "subspace" not in STOPWORDS


def test_a_run_is_cut_into_the_longest_phrases_some_claim_holds():
    index = FakeIndex(["the inverse power method", "a power method", "deflation"])
    got = analyze(index, "s", "Explain the inverse power method with deflation")
    assert _described(got) == [("phrase", "inverse power method"), ("term", "deflation")]
    # Its sub-phrases some claim holds, longest first, within it -- and no second probe.
    assert _subphrases(got) == [
        ("phrase", "inverse power", "inverse power method"),
        ("phrase", "power method", "inverse power method"),
        ("term", "inverse", "inverse power method"), ("term", "power", "inverse power method"),
        ("term", "method", "inverse power method")]
    assert index.probes == 1                                     # one round trip, always


def test_stopwords_and_punctuation_end_a_phrase_and_unheld_words_are_dropped():
    index = FakeIndex(["subspace iteration converges"])
    assert [(c.kind, c.phrase) for c in analyze(index, "s", "subspace, iteration").constraints] \
        == [("term", "subspace"), ("term", "iteration")]
    got = analyze(index, "s", "Tell me about subspace iteration on a zeppelin")
    assert _described(got) == [("phrase", "subspace iteration")]
    assert got.unmatched == ("zeppelin",)


def test_a_repeated_word_is_one_constraint():
    got = analyze(FakeIndex(["iteration"]), "s", "iteration iteration")
    assert [(c.i, c.kind, c.phrase) for c in got.constraints] == [(0, "term", "iteration")]


def test_a_model_span_consumes_its_words_and_may_hold_stopwords():
    index = FakeIndex(["we need to restart drawing"], spans=["need to restart", "the"])
    got = analyze(index, "s", "Do we need to restart the drawing?")
    assert [(c.kind, c.phrase) for c in got.constraints] == [
        ("span", "need to restart"), ("term", "drawing")]      # "the" is no key-phrase


def test_only_stopwords_or_unheld_words_is_no_constraint():
    index = FakeIndex(["subspace iteration"])
    assert analyze(index, "s", "what is it about?").constraints == ()
    assert analyze(index, "s", "zeppelin airship").unmatched == ("zeppelin", "airship")


# ------------------------------------------------------------------ the local corpus

def test_subspace_iteration_is_the_phrase_first_then_its_words(world):
    got = _candidates(world, "What is subspace iteration")
    assert _described(got.analysis) == [("phrase", "subspace iteration")]
    assert _subphrases(got.analysis) == [("term", "subspace", "subspace iteration"),
                                         ("term", "iteration", "subspace iteration")]
    ranked = got.ranked_ids()
    # The phrase's claims first; the claims holding only one of its words after them.
    assert ranked[:4] == PHRASE_HITS and set(ranked[4:]) == {"c2", "c3", "c4"}
    assert all(got.satisfies[n] == (0, 1, 2) for n in PHRASE_HITS)
    assert all(0 not in got.satisfies[n] for n in ("c2", "c3", "c4"))
    assert got.total == 7 and got.counts == (4, 5, 6)
    assert got.records["c1"]["engram_id"] == "e1"
    # Pool admission: c5 is in no engram and c7 only in a forgotten one; neither has a context.
    assert "engram_id" not in got.records["c5"] and "engram_id" not in got.records["c7"]
    assert "embedding" not in got.records["c1"]
    assert got.records["c6"]["text"] == NODES["c6"][2]


def test_the_union_is_every_claim_some_constraint_attributes(world):
    assert _candidates(world, "tell me about the Krylov subspace",
                       vector=_axis(3)).ranked_ids()[0] == "c3"
    # Asked near c3 (axis 3): "matrix" and "powers" sit with the question, "krylov" half does.
    got = _candidates(world, "Krylov matrix powers", vector=_axis(3))
    assert _described(got.analysis) == [("term", "krylov"), ("term", "matrix"), ("term", "powers")]
    assert got.ranked_ids() == ["c3", "c4", "c2"]
    assert got.satisfies == {"c3": (0, 1, 2), "c2": (0,), "c4": (1,)}
    assert got.counts == (2, 2, 1) and got.total == 3
    assert got.attributed_to(1) == ["c3", "c4"]
    assert got.idf == pytest.approx((math.log(9 / 2), math.log(9 / 2), math.log(9)))
    assert got.alignment[2] == 1.0 and got.alignment[0] < got.alignment[1] <= 1.0
    assert got.weights == pytest.approx(tuple(i * a for i, a in zip(got.idf, got.alignment)))
    row = got.describe()["constraints"][0]
    assert set(row) == {"kind", "value", "claims", "idf", "alignment", "weight", "facet"}


def test_a_framing_word_far_from_the_question_weighs_nothing(world):
    # Asked near the "subspace iteration" claims: "drawing" is a held word, but its claims (c8,
    # c9) sit below the scope's mean q . x, so it narrows nothing the question is about.
    got = _candidates(world, "subspace iteration drawing")
    value = {c.i: c.phrase for c in got.analysis.constraints}
    weight = {value[i]: w for i, w in enumerate(got.weights)}
    assert weight["drawing"] == 0.0 and weight["subspace iteration"] > 0
    assert got.ranked_ids()[:4] == PHRASE_HITS                    # drawing's claims last
    assert set(got.ranked_ids()[-2:]) == {"c8", "c9"}


def test_an_empty_intersection_still_serves_each_constraints_claims(world):
    got = _candidates(world, "Arnoldi matrix")                    # each held, never together
    assert got.ranked_ids() == ["c2", "c3", "c4"]                  # c3 and c4 tie on q . x = 0
    assert got.satisfies == {"c2": (0,), "c3": (1,), "c4": (1,)}


def test_a_rule_phrase_is_a_constraint_when_a_claim_stores_it(world):
    got = _candidates(world, "What did PR #42 do to subspace iteration?")
    assert _described(got.analysis) == [("rule", "gh:42"), ("phrase", "subspace iteration")]
    assert got.ranked_ids()[:4] == ["c6", "c1", "c7", "c5"]      # c6 satisfies both
    assert got.satisfies["c6"][:2] == (0, 1) and got.counts[:2] == (1, 4)
    assert got.alignment[0] == 1.0                                # a rule phrase is not aligned
    unstored = _candidates(world, "PR #43 subspace iteration")
    assert unstored.analysis.unmatched == ("gh:43",)
    assert unstored.ranked_ids()[:4] == PHRASE_HITS


def test_a_rule_phrase_alone_drives_the_read(world):
    got = _candidates(world, "anything at 512 MiB?")
    assert [c["kind"] for c in got.analysis.describe()["constraints"]] == ["rule"]
    assert got.ranked_ids() == ["c6"]


@pytest.mark.parametrize("text,query", [
    ("PR #42 set the API limit.", "PR #42"),
    ("The API limit is 512 MiB.", "512 MiB"),
    ("The entrypoint is src/sample/api.py.", "src/sample"),
    ("The migration ran yesterday.", "2026-10-04"),
])
def test_computed_rule_phrases_match_stored_annotations(world, text, query):
    from cognition.engram_query.constraint_search import LocalLiteralIndex, literal_candidates

    scope, nodes, _engrams = world
    row = {**_record("c1"), "node_id": "request-claim", "text": text}
    nodes.upsert_nodes(scope, [row])
    nodes.annotate(scope, ["request-claim"])
    precomputed = _candidates(world, query)
    assert "request-claim" in precomputed.ranked_ids()
    # The actual stateless readers have no phrase port. The identifier, quantity and location
    # channels still use the captured text, and a time the capture time, not any durable
    # store/model annotation.
    owned_nodes = Nodes(nodes.read_all(scope))
    before = owned_nodes.read_all(scope)
    owned = literal_candidates(LocalLiteralIndex(owned_nodes, Engrams()),
                               scope, query, _axis(0), asked_at=ASKED)
    assert owned.ranked_ids() == precomputed.ranked_ids()
    assert owned.counts == precomputed.counts
    assert owned_nodes.read_all(scope) == before


@pytest.mark.parametrize("query", ["subspace iteration", "PR #42", "2026-10-04"])
def test_local_constraint_query_prepares_corpus_once_and_refreshes_next_request(monkeypatch, query):
    from cognition import phrases

    nodes = Nodes([_record("c1"), _record("c6")])
    engrams = Engrams()
    search = resolve_search(nodes, engrams, policy_kernel())
    reads, annotated = [], []
    read_all, annotate = nodes.read_all, phrases.annotate_rule

    def counted_read(scope):
        reads.append(scope)
        return read_all(scope)

    def counted_annotate(text, *args, **kwargs):
        annotated.append(text)
        return annotate(text, *args, **kwargs)

    monkeypatch.setattr(nodes, "read_all", counted_read)
    monkeypatch.setattr(phrases, "annotate_rule", counted_annotate)
    first = search.constraint_candidates("s", query, _axis(0), asked_at=ASKED)
    assert first.ranked_ids()
    assert reads == ["s"]
    for record in nodes.records.values():
        assert annotated.count(record["text"]) == 1

    # Reuse the search object after the caller's memory changes. No retained corpus or phrases
    # may cross the request boundary, including a previous time window's captured timestamps.
    nodes.records.clear()
    reads.clear()
    annotated.clear()
    second = search.constraint_candidates("s", query, _axis(0), asked_at=ASKED)
    assert second.ranked_ids() == []
    assert reads == ["s"]
    assert annotated == [query]


def test_local_prepared_corpus_is_released_after_refusal():
    from cognition.engram_query.constraint_search import LocalLiteralIndex, literal_candidates

    nodes = Nodes([_record("c1")])
    index = LocalLiteralIndex(nodes, Engrams())
    with pytest.raises(ValueError, match="refusal"):
        with index.prepared("s"):
            assert literal_candidates(index, "s", "subspace iteration", _axis(0)).ranked_ids() == ["c1"]
            raise ValueError("refusal")
    assert index._prepared is None
    nodes.records.clear()
    with index.prepared("s"):
        assert literal_candidates(index, "s", "subspace iteration", _axis(0)).ranked_ids() == []
    assert index._prepared is None


@pytest.fixture
def quantity_world(world):
    scope, nodes, _engrams = world
    claims = {
        "quantity-first": "The cache budget is 512 MiB.",
        "quantity-second": "The process limit is 1024 MiB.",
        "quantity-both": "The cache budget is 512 MiB and the process limit is 1024 MiB.",
    }
    nodes.upsert_nodes(scope, [
        {"id": n, "node_id": n, "text": text, "timestamp": STAMP,
         "members": [], "metadata": {}, "embedding": [float(x) for x in _axis(0)]}
        for n, text in claims.items()])
    nodes.annotate(scope, claims)
    return world


@pytest.mark.parametrize("query", ["512 MiB and 1 GiB", "1 GiB and 512 MiB"])
def test_distinct_quantities_of_the_same_kind_are_two_constraints(quantity_world, query):
    got = _candidates(quantity_world, query)
    assert sorted(c.rule.num for c in got.analysis.constraints) == [512 * 2**20, 2**30]
    assert got.analysis.unmatched == ()
    # The claim holding both quantities first; then the rarer quantity (1 GiB, 2 claims) before
    # the commoner (512 MiB, 3); every other claim is attributed to its own one.
    assert got.ranked_ids() == ["quantity-both", "quantity-second", "quantity-first", "c6"]
    num = {c.i: c.rule.num for c in got.analysis.constraints}
    assert {n: sorted(num[i] for i in got.satisfies[n]) for n in got.ranked_ids()} == {
        "quantity-both": [512 * 2**20, 2**30], "quantity-first": [512 * 2**20],
        "quantity-second": [2**30], "c6": [512 * 2**20]}
    assert got.total == 4


@pytest.mark.parametrize("query", ["512 MiB and 512 MiB", "512 MiB and 0.5 GiB"])
def test_equivalent_quantities_consume_every_span_but_constrain_once(quantity_world, query):
    got = _candidates(quantity_world, query)
    assert set(got.ranked_ids()) == {"c6", "quantity-first", "quantity-both"}
    assert len(got.analysis.constraints) == 1
    assert got.analysis.constraints[0].rule.num == 512 * 2**20
    assert got.analysis.unmatched == ()


def test_a_repeated_identifier_consumes_every_span_but_constrains_once(world):
    got = _candidates(world, "PR #42 and PR #42")
    assert got.ranked_ids() == ["c6"]
    assert _described(got.analysis) == [("rule", "gh:42")]
    assert got.analysis.unmatched == ()


def test_a_model_span_needs_the_model_phrase_not_just_its_words(world):
    got = _candidates(world, "Do we need to restart drawing?")
    assert _described(got.analysis) == [("span", "need to restart"), ("term", "drawing")]
    assert got.ranked_ids() == ["c8", "c9"]
    assert got.satisfies == {"c8": (0, 1), "c9": (1,)}            # c9 has the words, no span
    assert _candidates(world, "need to restart").ranked_ids() == ["c8"]


def test_a_claim_level_model_label_is_no_span(world):
    got = _candidates(world, "asserted matrix iteration")
    assert ("span", "asserted") not in _described(got.analysis)


def test_exclusions_leave_the_results(world):
    got = _candidates(world, "subspace iteration", exclude_node_ids=["c1", "c7"])
    assert got.ranked_ids()[:2] == ["c6", "c5"] and got.total == 5
    assert not {"c1", "c7"} & set(got.ranked_ids())


def test_a_dimension_mismatch_is_typed(world):
    scope, *_rest = world
    with pytest.raises(DimensionMismatch):
        _search(world).constraint_candidates(scope, "subspace iteration", np.ones(DIM + 1))


def test_the_envelope_serves_the_satisfying_claims_in_rank_order(world):
    scope, nodes, engrams = world
    p = _processor(nodes, engrams)
    envelope = p.resolve_envelope(scope, "What is subspace iteration", asked_at=ASKED)
    delivered = [n.node_id for n in envelope.experience_nodes]
    assert delivered[:4] == PHRASE_HITS and set(delivered[4:]) == {"c2", "c3", "c4"}
    assert envelope.matched_node_id == "c1"
    # No engram: the constraints attributed claims, and c1's engram is not one of them.
    assert envelope.engram is None
    # Credit stays inside the matched claim's engram: c1, c2 and c6 are e1's; c3-c5 and c7 are not.
    assert p.last_credited_ids == ["c1", "c2", "c6"]
    score = envelope.retrieval_score
    assert score == p.last_constraint.score_for("c1")
    assert score["method"] == "literal_constraints"
    params = score["parameters"]
    assert (params["constraints"], params["satisfied"], params["candidates"],
            params["facets"]) == (3, 3, 7, 0)
    assert params["weight"] == pytest.approx(p.last_constraint.weight_of("c1"))
    assert score["components"] == [{"method": "dense_inner_product",
                                    "value": pytest.approx(1.0, abs=1e-6), "rank": 1}]
    assert p.last_match.score == score["value"]


def test_the_budget_spends_the_rank_order(world):
    scope, nodes, engrams = world
    budget = EvidenceBudget(limit_tokens=10**6, note_cost=lambda n: 1, fixed_cost=lambda e: 0,
                            recent_m=3, max_notes=2)
    envelope = _processor(nodes, engrams).resolve_envelope(scope, "subspace iteration",
                                                           budget=budget)
    assert [n.node_id for n in envelope.experience_nodes] == ["c1", "c7"]
    assert envelope.truncated


def test_a_query_matching_no_index_is_an_empty_scope(world):
    scope, nodes, engrams = world
    p = _processor(nodes, engrams)
    for query in ("what is it about?", "zeppelin airship"):
        with pytest.raises(EmptyScope):
            p.resolve_envelope(scope, query)
        assert p.last_credited_ids == []
        assert p.last_constraint.analysis.constraints == ()
    envelope = p.resolve_envelope(scope, "Arnoldi matrix")       # no claim holds both: still served
    assert [n.node_id for n in envelope.experience_nodes] == ["c2", "c3", "c4"]


def test_a_matched_claim_without_an_engram_serves_without_one(world):
    scope, nodes, engrams = world
    envelope = _processor(nodes, engrams).resolve_envelope(scope, "Rayleigh-Ritz extraction")
    assert [n.node_id for n in envelope.experience_nodes] == ["c5"]
    assert envelope.engram is None


def test_the_envelope_holds_only_the_attributed_claims(world):
    """No engram summary, lineage or strength history: the matched claim's engram is the first
    living one holding it, which no constraint retrieved. Neither is read, so a fold that retired
    that engram since the search leaves the evidence served and nothing credited."""
    scope, nodes, engrams = world

    class NoContext:
        """The engram reader as the processor sees it, refusing the context reads. The search
        keeps the real one: the reader uses engrams to find each claim's living engram."""

        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name in ("get_engram", "get_engram_without_members", "ledger_data"):
                def unread(*args, **kwargs):
                    raise AssertionError(f"constraint retrieval read {name}, which it does not serve")
                return unread
            return getattr(self._inner, name)

    reader = NoContext(engrams)
    p = EngramInducedQueryProcessor(embedder=FixedEmbedder(_axis(0)), kernel=policy_kernel(),
                                    nodes=nodes, engrams=reader, search=_search(world),
                                    retrieval=CONSTRAINT)
    envelope = p.resolve_envelope(scope, "What is subspace iteration", asked_at=ASKED)
    assert envelope.engram is None
    assert {n.node_id for n in envelope.experience_nodes} == set(p.last_constraint.ranked_ids())
    assert p.last_credited_ids == ["c1", "c2", "c6"]

    reader.member_node_ids = lambda scope, engram_id: []     # e1 retired after the search
    envelope = p.resolve_envelope(scope, "What is subspace iteration", asked_at=ASKED)
    assert envelope.matched_node_id == "c1" and p.last_credited_ids == []


def test_constraint_is_a_retrieval_and_every_search_offers_it(world):
    from cognition.engram_query import RETRIEVALS
    from cognition.engram_query.search import InProcessSearch, KernelSearch
    assert CONSTRAINT in RETRIEVALS
    for cls in (InProcessSearch, KernelSearch):
        assert callable(getattr(cls, "constraint_candidates", None))
    assert callable(getattr(_search(world), "constraint_candidates", None))


def test_a_literal_constraint_documents_its_rule():
    from cognition.engram_query.phrase_channels import Constraint
    rule = Constraint(0, "location", "path:examples/drawing")
    doc = LiteralConstraint(3, "rule", rule.value, rule).document()
    assert doc["i"] == 3 and doc["kind"] == "rule" and doc["channel"] == "location"
    assert doc["prefix"] == "path:examples/drawing/%"
    assert LiteralConstraint(0, "term", "krylov").document() == {
        "i": 0, "kind": "term", "phrase": "krylov"}


# ------------------------------------------------------------------ facets

def _profile(spec):
    """``{node_id: (satisfied positions, q . x)}`` as `rank_union`'s rows."""
    return [(n, tuple(sat), d) for n, (sat, d) in spec.items()]


def test_a_broad_constraint_holding_a_narrow_one_is_its_parent():
    narrow = {"q1", "q2", "q3"}
    book_a, book_b = {f"a{k}" for k in range(40)}, {f"b{k}" for k in range(40)}
    sets = {0: narrow, 1: book_a | {"q1", "q2"}, 2: book_b | {"q3"}}
    assert hierarchy(sets) == {0: (1, 2)}                         # 2/3 and 1/3, covering 3/3
    # Not broad enough (under PARENT_BREADTH x), or holding too little of it, is no parent.
    assert hierarchy({0: narrow, 1: {"q1", "q2", "a0", "a1"}}) == {}
    assert hierarchy({0: narrow, 1: book_a | {"q1"}}) == {}       # 1/3 < 90% coverage


def test_facets_leave_the_score_and_take_turns_within_each_tier():
    spec = {"q-a1": ((0, 1), 0.9), "q-a2": ((0, 1), 0.8), "q-b1": ((0, 2), 0.5),
            "q-b2": ((0, 2), 0.4)}
    spec.update({f"a{k}": ((1,), 0.6 - k / 100) for k in range(40)})
    spec.update({f"b{k}": ((2,), 0.99 - k / 100) for k in range(40)})
    got = rank_union(_profile(spec), [0, 1, 2], scope_size=200)
    order, weights = got.order, got.weights
    assert got.facets == (1, 2) and got.parents == {0: (1, 2)} and got.unscored == (1, 2)
    assert weights[0] == pytest.approx(math.log(200 / 4))
    # Topic claims first, the books in turn; book-only claims after, the books in turn again,
    # each by q . x -- b0 outscores every topic claim on q . x and still comes after them.
    assert order[:4] == ["q-a1", "q-b1", "q-a2", "q-b2"]
    assert order[4:8] == ["b0", "a0", "b1", "a1"]
    assert len(order) == len(spec) == len(set(order))


def test_a_claim_under_two_facets_is_taken_once_and_unfaceted_claims_get_a_turn():
    dense = {"a1": .9, "none": .85, "b1": .8, "a2": .7, "b2": .6, "both": .55, "a3": .5,
             "b3": .4, "a4": .3, "b4": .2}
    spec = {n: ((0,) + ((1,) if n[0] == "a" else (2,) if n[0] == "b" else ()), d)
            for n, d in dense.items() if n != "both"}
    spec["both"] = ((0, 1, 2), dense["both"])
    spec.update({f"x{k:03d}": ((1, 2), 0.1) for k in range(100)})
    got = rank_union(_profile(spec), [0, 1, 2], scope_size=300)
    order = got.order
    assert got.facets == (1, 2)                                   # 9 of the 10 fall under one
    assert order[:10] == ["a1", "none", "b1", "a2", "b2", "both", "b3", "a3", "b4", "a4"]
    assert len(order) == len(set(order)) == len(spec)


def test_without_facets_the_order_is_weight_then_dense():
    spec = {"rare": ((0,), 0.1), "common": ((1,), 0.9), "both": ((0, 1), 0.0),
            "c2": ((1,), 0.5), "c3": ((1,), 0.4)}
    got = rank_union(_profile(spec), [0, 1], scope_size=10)
    assert got.weights[0] > got.weights[1]                        # 2 claims against 4
    assert got.facets == () and got.order == ["both", "rare", "common", "c2", "c3"]


def test_many_distinct_tiers_do_not_rescan_the_full_profile():
    class CountedProfile(list):
        visits = 0

        def __iter__(self):
            for row in super().__iter__():
                self.visits += 1
                yield row

    rng = random.Random(689)
    profile = CountedProfile(
        (f"claim-{k:04d}", tuple(i for i in range(48) if rng.random() < 0.35), rng.random())
        for k in range(43))
    got = rank_union(profile, list(range(48)), len(profile), scope_mean=0)
    # Count work, not machine-dependent elapsed time. Ranking many distinct tiers must
    # not walk the entire union per tier, even though only 200 results will be served.
    assert profile.visits <= 3 * len(profile)
    assert not got.facets
    scores = {n: round(sum(got.weights[i] for i in sat), 9) for n, sat, _ in profile}
    assert len(set(scores.values())) > len(profile) // 2
    assert got.order == [n for n, _s, _d in sorted(
        profile, key=lambda row: (-scores[row[0]], -row[2], row[0]))]


def test_alignment_scales_only_what_sits_above_the_scope_mean():
    spec = {"t1": ((0,), 0.9), "t2": ((0,), 0.7), "f1": ((1,), 0.2), "f2": ((1,), 0.4)}
    got = rank_union(_profile(spec), [0, 1], scope_size=20, scope_mean=0.3)
    assert got.alignment == {0: 1.0, 1: pytest.approx(0.0)}       # 0.8 - 0.3 vs 0.3 - 0.3
    assert got.order[:2] == ["t1", "t2"]
    # Not aligned (a rule phrase, say): its weight stays the idf.
    kept = rank_union(_profile(spec), [0, 1], scope_size=20, scope_mean=0.3, aligned=[0])
    assert kept.alignment[1] == 1.0
    # Nothing above the mean: no alignment at all.
    flat = rank_union(_profile(spec), [0, 1], scope_size=20, scope_mean=0.95)
    assert flat.alignment == {0: 1.0, 1: 1.0}


def test_a_facets_sub_phrases_leave_the_score_with_it():
    spec = {"q1": ((0, 1, 3), 0.9), "q2": ((0, 2), 0.8)}
    spec.update({f"a{k}": ((1, 3), 0.5) for k in range(30)})
    spec.update({f"b{k}": ((2,), 0.5) for k in range(30)})
    # 3 is a sub-phrase within facet 1 ("bau" within "trefethen bau"): unscored, like 1.
    got = rank_union(_profile(spec), [0, 1, 2, 3], scope_size=100, within={3: 1})
    assert got.facets == (1, 2) and got.unscored == (1, 2, 3)
    assert got.order[:2] == ["q1", "q2"]
    # The a-claims would otherwise outrank the b-claims on the sub-phrase's weight alone.
    assert got.order[2:4] in (["a0", "b0"], ["b0", "a0"])


BOOKS = {"tb": "Trefethen-Bau.pdf", "bf": "Burden-Faires.pdf"}


@pytest.fixture
def book_world(world):
    """Two books: 40 claims each that cite one, and the QR factorization in both (two in
    Trefethen & Bau, one in Burden & Faires). Book-only claims sit nearer the query (axis 0) than
    some QR claims, so only the facet order puts the topic first."""
    scope, nodes, _engrams = world
    claims = {"qr-tb1": ("tb", "Householder triangularization computes a QR factorization", 0.0),
              "qr-tb2": ("tb", "The reduced QR factorization keeps n columns of Q", 0.3),
              "qr-bf1": ("bf", "Givens rotations build the QR factorization of A", 0.6)}
    for k in range(40):
        for book, offset in (("tb", 0.05), ("bf", 0.055)):
            claims[f"{book}-{k:02d}"] = (book, f"Section {k} covers topic {k}", offset + k / 100)
    rows = []
    for n, (book, text, wobble) in claims.items():
        v = np.zeros(DIM)
        v[0], v[6] = 1.0, wobble
        rows.append({"id": n, "node_id": n, "text": f"{text}, per {BOOKS[book]}.",
                     "timestamp": STAMP, "members": [], "metadata": {},
                     "embedding": [float(x) for x in v / np.linalg.norm(v)]})
    nodes.upsert_nodes(scope, rows)
    return world


def test_the_books_become_facets_of_the_topic(book_world):
    got = _candidates(book_world, "What is the QR factorization according to Trefethen & Bau, "
                                  "and Burden & Faires")
    names = {c.i: c.phrase for c in got.analysis.constraints}
    assert [names[i] for i in got.facets] == ["trefethen bau", "burden faires"]
    assert {names[k]: [names[p] for p in v] for k, v in got.parents.items()} == {
        "qr factorization": ["trefethen bau", "burden faires"]}
    ranked = got.ranked_ids()
    # The topic, the books in turn (Trefethen & Bau's best is nearer the query, so it starts).
    assert ranked[:3] == ["qr-tb1", "qr-bf1", "qr-tb2"]
    # Then each book's own claims in turn, best first by q . x.
    assert ranked[3:7] == ["tb-00", "bf-00", "tb-01", "bf-01"]
    row = {c["value"]: c for c in got.describe()["constraints"]}
    assert row["trefethen bau"]["facet"] and not row["qr factorization"]["facet"]
    assert row["qr factorization"]["under"] == ["trefethen bau", "burden faires"]
    assert got.score_for("qr-bf1")["parameters"]["facets"] == 2


def test_a_phrase_that_holds_enough_keeps_its_reading(world, monkeypatch):
    import cognition.engram_query.constraint_search as constraint_search
    # "subspace iteration" holds 4 claims: at a threshold of 4 it is not narrow, so its words
    # ("subspace", "iteration") are not admitted and c2, c3, c4 never enter.
    monkeypatch.setattr(constraint_search, "RELAX_BELOW", 4)
    got = _candidates(world, "What is subspace iteration")
    assert _described(got.analysis) == [("phrase", "subspace iteration")]
    assert _subphrases(got.analysis) == []
    assert got.ranked_ids() == PHRASE_HITS and got.total == 4 and got.counts == (4,)
    # One above, it is narrow again, and they are.
    monkeypatch.setattr(constraint_search, "RELAX_BELOW", 5)
    relaxed = _candidates(world, "What is subspace iteration")
    assert len(_subphrases(relaxed.analysis)) == 2 and relaxed.total == 7


def test_a_phrase_and_its_sub_phrases_are_credited_once():
    from cognition.engram_query.constraint_search import _score
    weights = {0: 3.0, 1: 2.0, 2: 1.0, 3: 0.5}
    within = {1: 0, 2: 0}                        # 1 and 2 are sub-phrases of phrase 0
    assert _score((0, 1, 2), weights, (), within) == 3.0      # the phrase, not 3 + 2 + 1
    assert _score((1, 2), weights, (), within) == 2.0         # the best sub-phrase held
    assert _score((0, 1, 2, 3), weights, (), within) == 3.5   # another constraint still adds
    assert _score((0, 3), weights, (3,), within) == 3.0       # unscored adds nothing


def test_only_eligible_constraints_become_facets():
    spec = {"q1": ((0, 1), 0.9), "q2": ((0, 1), 0.8)}
    spec.update({f"x{k}": ((1,), 0.5) for k in range(40)})
    assert rank_union(_profile(spec), [0, 1], scope_size=100).facets == (1,)
    # A single word ("task") broad enough to hold the topic is not a category of it.
    assert rank_union(_profile(spec), [0, 1], scope_size=100, facet_eligible=[0]).facets == ()


ASKED_LATER = datetime(2026, 10, 21, 17, 0, tzinfo=timezone.utc)
NEW_YORK = "America/New_York"
#: node -> (recorded at, claim). ``w2`` was recorded at 22:00 on Oct 13 in New York, which is
#: Oct 14 in UTC; ``w3`` MENTIONS Oct 13 but was recorded two days later.
TIMED = {
    "w1": ("2026-10-13T15:00:00Z", "Rebuilt the image cache."),
    "w2": ("2026-10-14T02:00:00Z", "Checked the image cache."),
    "w3": ("2026-10-15T12:00:00Z", "The image cache was stale on 2026-10-13."),
}


@pytest.fixture
def time_world(world):
    scope, nodes, _engrams = world
    nodes.upsert_nodes(scope, [
        {"id": n, "node_id": n, "text": text, "timestamp": at, "members": [], "metadata": {},
         "embedding": [float(x) for x in _axis(2)]} for n, (at, text) in TIMED.items()])
    nodes.annotate(scope, TIMED)
    return world


def _zoned(world, query, tz=None, vector=None, **kwargs):
    from zoneinfo import ZoneInfo
    scope, *_rest = world
    return _search(world).constraint_candidates(
        scope, query, _axis(2) if vector is None else vector, asked_at=ASKED_LATER,
        **({"tz": ZoneInfo(tz)} if tz else {}), **kwargs)


def test_a_time_selects_claims_by_when_they_were_recorded_not_dates_they_mention(time_world):
    utc = _zoned(time_world, "What was done on October 13?")
    assert [c.kind for c in utc.analysis.constraints] == ["time"]
    assert utc.ranked_ids() == ["w1"]                     # w3 mentions the day; it is not of it
    assert utc.window["selection"] == "coverage" and utc.window["claim_count"] == 1
    # In New York, Oct 13 runs to 04:00Z on the 14th, so w2 was recorded on it too.
    ny = _zoned(time_world, "What was done on October 13?", NEW_YORK)
    assert ny.ranked_ids() == ["w1", "w2"]
    assert ny.window == {"from": "2026-10-13T04:00:00Z", "to": "2026-10-14T04:00:00Z",
                         "claim_count": 2, "session_count": 2, "document_count": 0,
                         "selection": "coverage"}


def test_an_empty_window_is_unmatched_and_the_other_constraints_still_serve(time_world):
    got = _zoned(time_world, "subspace iteration on 2026-10-20", vector=_axis(0))
    assert got.analysis.unmatched == ("time:2026-10-20",)
    assert got.window is None and got.ranked_ids()[:4] == PHRASE_HITS
    scope, nodes, engrams = time_world
    with pytest.raises(EmptyScope):
        _processor(nodes, engrams).resolve_envelope(scope, "What was done on 2026-10-20?",
                                                    asked_at=ASKED_LATER)


def test_a_topic_inside_a_window_ranks_only_the_window(time_world):
    got = _zoned(time_world, "subspace iteration on 2026-10-04", vector=_axis(0))
    assert got.window["selection"] == "ranked"
    assert got.window["claim_count"] == len(NODES)        # every c* was recorded on 10-04
    assert got.ranked_ids()[:4] == PHRASE_HITS
    assert not {"w1", "w2", "w3"} & set(got.ranked_ids())
    # Outside any window, the same topic reaches the w* claims first (c9's "cache" after them);
    # inside Oct 13 only w1.
    assert set(_zoned(time_world, "image cache").ranked_ids()[:3]) == {"w1", "w2", "w3"}
    inside = _zoned(time_world, "image cache on October 13")
    assert inside.ranked_ids() == ["w1"] and inside.window["selection"] == "ranked"


def test_activity_words_frame_a_time_question_and_only_a_time_question():
    index = FakeIndex(["The work queue stalled.", "Summary of the work."])
    assert _described(analyze(index, "s", "work queue")) == [("phrase", "work queue")]
    timed = analyze(index, "s", "What work happened on 2026-10-13?", ASKED)
    assert _described(timed) == [] and timed.unmatched == ("time:2026-10-13",)


def test_a_coverage_window_offers_no_engram_and_credits_nothing(time_world):
    scope, nodes, engrams = time_world
    p = _processor(nodes, engrams)
    envelope = p.resolve_envelope(scope, "What was done on October 13?", asked_at=ASKED_LATER,
                                  timezone=NEW_YORK)
    assert [n.node_id for n in envelope.experience_nodes] == ["w1", "w2"]
    assert envelope.engram is None and p.last_credited_ids == []
    assert envelope.timezone == NEW_YORK
    assert envelope.window == {"from": "2026-10-13T04:00:00Z", "to": "2026-10-14T04:00:00Z",
                               "claim_count": 2, "session_count": 2, "document_count": 0,
                               "selection": "coverage", "claims_shown": 2,
                               "sessions_shown": 2, "timezone": NEW_YORK}
    budget = EvidenceBudget(limit_tokens=10**6, note_cost=lambda n: 1, fixed_cost=lambda e: 0,
                            max_notes=1)
    bounded = p.resolve_envelope(scope, "What was done on October 13?", asked_at=ASKED_LATER,
                                 timezone=NEW_YORK, budget=budget)
    assert bounded.window["claims_shown"] == 1 and bounded.window["claim_count"] == 2


def test_an_unknown_zone_is_a_value_error(world):
    scope, nodes, engrams = world
    with pytest.raises(ValueError):
        _processor(nodes, engrams).resolve_envelope(scope, "subspace iteration",
                                                    timezone="Mars/Olympus_Mons")


def test_coverage_takes_every_session_and_stretch_before_a_second_claim():
    from cognition.engram_query.constraint_search import coverage_order, session_of
    hour = 3600.0
    rows = [
        ("cc:A:0-9#0", 0.0), ("cc:A:0-9#1", 60.0), ("cc:A:10-19#0", 5 * hour),
        ("cc:A/agent-x:0-3#0", 100.0), ("cc:A/agent-x:0-3#1", 200.0),
        ("cc:B:0-1#0", 2 * hour), ("cc:B:0-1#1", 2 * hour + 30),
        ("cc:memory-1:doc:k1:0#0", 3 * hour), ("cc:memory-2:doc:k2:p0:0#0", 4 * hour),
    ]
    order = coverage_order(rows, 0.0, 24 * hour)
    assert sorted(order) == sorted(n for n, _t in rows)
    # Round one: one claim per root, in the order the roots first appear (A, B, documents).
    assert [session_of(n)[0] for n in order[:3]] == ["cc:A", "cc:B", "documents"]
    # A's turns alternate between its own transcript and its subagent's, and its own turns
    # alternate between its two stretches (hour 0 and hour 5) before a second claim of either.
    a = [n for n in order if session_of(n)[0] == "cc:A"]
    assert a[:4] == ["cc:A:0-9#0", "cc:A/agent-x:0-3#0", "cc:A:10-19#0", "cc:A/agent-x:0-3#1"]
    # Documents are one group: their two files take that group's turns.
    docs = [n for n in order if session_of(n)[2]]
    assert docs == ["cc:memory-1:doc:k1:0#0", "cc:memory-2:doc:k2:p0:0#0"]
    assert coverage_order(list(reversed(rows)), 0.0, 24 * hour) == order


def test_a_claim_ids_coordinates_name_its_session():
    from cognition.engram_query.constraint_search import DOCUMENTS, session_of
    assert session_of("example-client:s1:0-5#2") == ("example-client:s1", "example-client:s1", False)
    assert session_of("example-client:s1/agent-a1:0-5#2") == ("example-client:s1",
                                                          "example-client:s1/agent-a1", False)
    assert session_of("example-client:memory-9:doc:abc:p0:0#1") == (
        DOCUMENTS, "example-client:memory-9:abc", True)
    assert session_of("c1") == ("c1", "c1", False)
