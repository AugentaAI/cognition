"""Test hybrid retrieval with synthetic records."""
from __future__ import annotations

import math

import numpy as np
import pytest
from sample_readers import sample_corpus
from cognition.engram_query import policy_kernel
from cognition.engram_query.evidence import EvidenceBudget
from cognition.engram_query.hybrid import (BM25, HybridCandidates, fuse, in_process,
                                           tokenize)
from cognition.engram_query.processor import EngramInducedQueryProcessor

DIM = 8


def _axis(i: int, wobble: float = 0.0) -> list:
    v = np.zeros(DIM)
    v[i] = 1.0
    v[(i + 1) % DIM] = wobble
    return list(v / np.linalg.norm(v))


#: node -> (engram or None, embedding, timestamp, claim). The query vector is axis 0, so S2 lands
#: in e1; the connection notes are in e2, in no engram at all (h6, not folded yet) and in e3, which
#: is forgotten (h9). h6 and h9 are the best lexical matches and h9 the second-best dense one, so a
#: pool that let either in would show it. h7 is the newest note and relevant to nothing.
NODES = {
    "h1": ("e1", _axis(0), "2026-10-04T12:00:00Z", "Merged PR #42, which fixes the token cap."),
    "h2": ("e1", _axis(0, 0.2), "2026-10-04T12:00:00Z", "Updated the cap."),
    "h3": ("e1", _axis(0, 0.4), "2026-10-04T12:00:00Z", "Nothing here names the thing asked about."),
    "h4": ("e2", _axis(3), "2026-10-04T12:00:00Z",
           "The drawing app failed on the connection timeout."),
    "h5": ("e2", _axis(3, 0.2), "2026-10-04T12:00:00Z",
           "Restarted the connection pool after the timeout."),
    "h6": (None, _axis(5), "2026-10-04T12:00:00Z", "connection pool size raised to 40."),
    "h7": ("e2", _axis(4), "2026-10-11T12:00:00Z", "Unrelated note about the console theme."),
    "h9": ("e3", _axis(0, 0.1), "2026-10-04T12:00:00Z",
           "connection pool pool drained before the cap fix."),
}
FORGOTTEN = {"e3"}
#: The hybrid pool: members of living engrams.
LIVING = [n for n, (e, *_rest) in NODES.items() if e and e not in FORGOTTEN]


def _record(node_id: str, text: str = None) -> dict:
    _engram, embedding, timestamp, claim = NODES[node_id]
    return {"id": node_id, "node_id": node_id, "text": text or claim, "timestamp": timestamp,
            "members": ["user"], "metadata": {}, "embedding": [float(x) for x in embedding],
            "scope": "unused"}


class FixedEmbedder:
    def __init__(self, vector):
        self.vector = np.asarray(vector, dtype=np.float32)

    def embed(self, text):
        return self.vector


@pytest.fixture
def world():
    return sample_corpus(NODES, _record, FORGOTTEN)


def _processor(nodes, engrams, retrieval="hybrid"):
    return EngramInducedQueryProcessor(embedder=FixedEmbedder(_axis(0)), kernel=policy_kernel(),
                                       nodes=nodes, engrams=engrams, retrieval=retrieval)


def _budget(max_notes: int, recent_m: int = 0) -> EvidenceBudget:
    return EvidenceBudget(limit_tokens=10**6, note_cost=lambda n: 1, fixed_cost=lambda e: 0,
                          recent_m=recent_m, max_notes=max_notes)


# ------------------------------------------------------------------ tokenizer, BM25, fusion

def test_tokenize_keeps_digits_and_ignores_single_letters():
    assert tokenize("Mixed up 123 into base-64, a b 7 x86_64; Ünï café") == [
        "mixed", "up", "123", "into", "base", "64", "7", "x86", "64", "caf"]
    assert tokenize("") == [] and tokenize(None) == []


def test_bm25_is_okapi_with_the_measured_parameters():
    docs = {"a": "connection pool", "b": "connection timeout on the drawing app", "c": "theme"}
    top = BM25(docs).top(["connection", "pool", "pool"], 3)
    n, avg = 3, (2 + 6 + 1) / 3

    def term(df, f, dl):
        return math.log(1 + (n - df + 0.5) / (df + 0.5)) * f * 2.2 / (
            f + 1.2 * (0.25 + 0.75 * dl / avg))

    assert [d for d, _ in top] == ["a", "b"]                      # "c" shares no term
    assert top[0][1] == pytest.approx(term(2, 1, 2) + 2 * term(1, 1, 2))   # "pool" asked twice
    assert top[1][1] == pytest.approx(term(2, 1, 6))
    assert BM25(docs).top(["connection"], 3, exclude=["a"]) == [("b", pytest.approx(term(2, 1, 6)))]


def test_fusion_is_reciprocal_rank_with_ties_on_node_id():
    assert fuse(["x", "y"], ["y", "z"]) == ["y", "x", "z"]
    assert fuse(["b"], ["a"]) == ["a", "b"]                       # equal scores: by id
    candidates = HybridCandidates(dense=[("x", 1.0), ("gone", 0.9)], lexical=[("y", 2.0)],
                                  records={"x": {}, "y": {}})
    assert candidates.ranked_ids() == ["x", "y"]                  # no record, not served


def test_in_process_ranks_exactly_the_records_it_is_given():
    """The pool is the caller's (`search._hybrid_in_process` passes the living engrams'
    members); `in_process` ranks what it is given and nothing else."""
    every = in_process([_record(n) for n in NODES], _axis(0), tokenize("connection pool"),
                       dense_k=2, lexical_k=2)
    assert [n for n, _ in every.dense] == ["h1", "h9"]
    got = in_process([_record(n) for n in LIVING], _axis(0), tokenize("connection pool"),
                     dense_k=2, lexical_k=2)
    assert [n for n, _ in got.dense] == ["h1", "h2"]
    assert [n for n, _ in got.lexical] == ["h5", "h4"]
    assert set(got.records) == {"h1", "h2", "h4", "h5"}
    assert all("embedding" not in r for r in got.records.values())


# ------------------------------------------------------------------ full corpus

def test_candidates_match_reference_scores(world):
    """Over the living engrams' members, BM25's statistics included: h6 and h9 share both query
    terms, so counting them in N, df or the mean length would move every score below."""
    scope, nodes, engrams = world
    search = _processor(nodes, engrams)._search()
    got = search.hybrid_candidates(scope, np.asarray(_axis(0)), tokenize("connection pool"),
                                   dense_k=2, lexical_k=2)
    assert [n for n, _ in got.dense] == ["h1", "h2"]
    assert [n for n, _ in got.lexical] == ["h5", "h4"]
    assert [s for _, s in got.dense] == pytest.approx([1.0, 1 / math.sqrt(1.04)], abs=1e-6)
    texts = {n: NODES[n][3] for n in LIVING}
    assert [s for _, s in got.lexical] == pytest.approx(
        [s for _, s in BM25(texts).top(tokenize("connection pool"), 2)], abs=1e-9)
    assert got.records["h5"]["text"] == texts["h5"] and "embedding" not in got.records["h5"]


def test_unfolded_and_forgotten_nodes_are_never_candidates(world):
    """h6 (no engram yet) and h9 (only a forgotten engram) are the question's best lexical
    matches and h9 its second-best dense one; neither is a candidate at any depth."""
    scope, nodes, engrams = world
    got = _processor(nodes, engrams)._search().hybrid_candidates(
        scope, np.asarray(_axis(0)), tokenize("connection pool"), dense_k=100, lexical_k=100)
    assert {n for n, _ in got.dense} == set(LIVING)
    assert {n for n, _ in got.lexical} == {"h4", "h5"}
    assert set(got.records) == set(LIVING)


def test_a_hybrid_recall_serves_other_living_engrams_notes_and_no_others(world):
    scope, nodes, engrams = world
    processor = _processor(nodes, engrams)
    envelope = processor.resolve_envelope(scope, "connection pool", budget=_budget(100))
    served = {n.node_id for n in envelope.experience_nodes}
    assert {"h4", "h5"} <= served                 # e2's notes, outside the matched engram
    assert not served & {"h6", "h9"}              # unfolded, and held only by forgotten e3
    assert envelope.engram.engram_id == "e1" and envelope.matched_node_id == "h1"
    assert envelope.total_members == len(LIVING)  # every pooled node is a dense candidate at 25
    assert processor.last_hybrid.lexical[0][0] == "h5"
    engram = _processor(nodes, engrams, retrieval="engram").resolve_envelope(
        scope, "connection pool", budget=_budget(100))
    assert {n.node_id for n in engram.experience_nodes} == {"h1", "h2", "h3"}


def test_a_hybrid_recall_credits_only_the_matched_engrams_delivered_notes(world):
    """The activation drives the fold's plasticity, so hybrid changes what is served and not
    what is credited: the delivered notes that belong to the engram S2 matched."""
    scope, nodes, engrams = world
    processor = _processor(nodes, engrams)
    envelope = processor.resolve_envelope(scope, "connection pool", budget=_budget(100))
    assert {"h4", "h5"} <= {n.node_id for n in envelope.experience_nodes}
    assert processor.last_credited_ids == ["h1", "h2", "h3"]
    engram = _processor(nodes, engrams, retrieval="engram")
    served = engram.resolve_envelope(scope, "connection pool", budget=_budget(2))
    assert engram.last_credited_ids == sorted(n.node_id for n in served.experience_nodes)


def test_the_budget_spends_the_fused_order_with_no_recency_slot(world):
    scope, nodes, engrams = world
    processor = _processor(nodes, engrams)
    # recent_m=5 would put h7, the newest note, ahead of everything the question resembles.
    envelope = processor.resolve_envelope(scope, "connection pool", budget=_budget(3, recent_m=5))
    order = processor.last_hybrid.ranked_ids()
    expected = ["h1"] + [n for n in order if n != "h1"][:2]       # the matched note leads
    assert {n.node_id for n in envelope.experience_nodes} == set(expected)
    assert "h7" not in expected and envelope.truncated


def test_excluded_ids_are_neither_candidates_nor_notes(world):
    scope, nodes, engrams = world
    processor = _processor(nodes, engrams)
    envelope = processor.resolve_envelope(scope, "connection pool", budget=_budget(100),
                                          exclude_node_ids={"h5"})
    assert "h5" not in {n.node_id for n in envelope.experience_nodes}
    assert "h5" not in processor.last_hybrid.records


def test_an_unknown_retrieval_or_a_search_without_candidates_is_refused(world):
    scope, nodes, engrams = world
    with pytest.raises(ValueError, match="retrieval must be one of"):
        _processor(nodes, engrams, retrieval="dense").resolve_envelope(scope, "connection")
    processor = _processor(nodes, engrams)

    class OnlyTopMatch:
        def __init__(self, inner):
            self.inner = inner

        def top_match(self, *args, **kwargs):
            return self.inner.top_match(*args, **kwargs)

    processor.search = OnlyTopMatch(processor._search())
    with pytest.raises(ValueError, match="needs a search with hybrid_candidates"):
        processor.resolve_envelope(scope, "connection", budget=_budget(10))
