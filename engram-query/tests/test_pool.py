"""Test pool retrieval with synthetic records."""
from __future__ import annotations

import numpy as np
import pytest

from cognition.engram_query import (EmptyScope, EngramInducedQueryProcessor,
    EvidenceOverBudget, content_blocks, context_budget, policy_kernel, render_messages,
    DimensionMismatch, resolve_search, tokenize)
from cognition.engram_query.evidence import EvidenceBudget
from cognition.engram_query.hybrid import in_process
from cognition.engram_query.search import dimension_mismatch

# Reuse the established corpus with living, orphan and forgotten claims.
from test_hybrid import (DIM, NODES, FixedEmbedder, _axis, _record, world)  # noqa: F401


def processor(nodes, engrams, vector=None):
    return EngramInducedQueryProcessor(nodes=nodes, engrams=engrams, kernel=policy_kernel(),
        embedder=FixedEmbedder(_axis(0) if vector is None else vector), retrieval="pool")


def test_pool_matches_full_corpus_dense_and_bm25(world):
    scope, nodes, engrams = world
    search = resolve_search(nodes, engrams, policy_kernel())
    query, vector = "connection pool timeout", _axis(0)
    expected = in_process([_record(n) for n in NODES], vector, tokenize(query))
    got = search.pool_candidates(scope, vector, tokenize(query))
    assert got.ranked_ids() == expected.ranked_ids()
    assert [n for n, _ in got.dense] == [n for n, _ in expected.dense]
    assert [n for n, _ in got.lexical] == [n for n, _ in expected.lexical]
    assert [s for _, s in got.dense] == pytest.approx([s for _, s in expected.dense], abs=1e-6)
    assert [s for _, s in got.lexical] == pytest.approx([s for _, s in expected.lexical], abs=1e-6)
    assert "h6" in got.records and "h9" in got.records
    assert "engram_id" not in got.records["h6"]
    assert "engram_id" not in got.records["h9"]
    assert got.records["h1"]["engram_id"] == "e1"


def test_single_claim_without_any_engram_is_recalled_without_invented_summary(world):
    scope, nodes, engrams = world
    scope += "-singleton"
    nodes.upsert_nodes(scope, [_record("h6")])
    assert engrams.count_living(scope) == 0
    p = processor(nodes, engrams, _axis(5))
    envelope = p.resolve_envelope(scope, "connection pool size", budget=context_budget(100))
    assert envelope.engram is None
    assert [n.node_id for n in envelope.experience_nodes] == ["h6"]
    assert p.last_credited_ids == []
    assert [b["type"] for b in content_blocks(envelope, "content-v3")] == ["claim"]
    messages = render_messages("connection pool size", envelope)
    assert "Do not invent a consolidated summary or formation history" in messages[0]["content"]
    prompt = messages[1]["content"]
    assert NODES["h6"][-1] in prompt
    assert "=== ENGRAM" not in prompt and "=== LINEAGE" not in prompt
    assert "=== STRENGTH HISTORY" not in prompt


def test_members_and_orphans_are_served_together_not_only_as_empty_fallback(world):
    scope, nodes, engrams = world
    p = processor(nodes, engrams)
    envelope = p.resolve_envelope(scope, "Merged PR token cap", budget=context_budget(6000))
    assert envelope.engram is not None and envelope.engram.engram_id == "e1"
    assert {n.node_id for n in envelope.experience_nodes} == set(NODES)
    assert "h6" in {n.node_id for n in envelope.experience_nodes}
    assert set(p.last_credited_ids) <= {"h1", "h2", "h3"}


def test_physical_retraction_and_query_exclusion_remove_claims(world):
    scope, nodes, engrams = world
    nodes.retract_nodes(scope, ["h6", "h9"])
    p = processor(nodes, engrams)
    envelope = p.resolve_envelope(scope, "connection pool timeout", exclude_node_ids=["h4"])
    assert not ({"h4", "h6", "h9"} & {n.node_id for n in envelope.experience_nodes})
    assert "h5" in {n.node_id for n in envelope.experience_nodes}


def test_empty_and_unaffordable_singleton_have_typed_failures(world):
    scope, nodes, engrams = world
    p = processor(nodes, engrams)
    with pytest.raises(EmptyScope):
        p.resolve_envelope(scope + "-empty", "connection")
    with pytest.raises(EvidenceOverBudget):
        p.resolve_envelope(scope, "connection", budget=EvidenceBudget(
            limit_tokens=1, note_cost=lambda n: 10, fixed_cost=lambda e: 0))
    envelope = p.resolve_envelope(scope, "connection", budget=EvidenceBudget(
        limit_tokens=2, note_cost=lambda n: 1, fixed_cost=lambda e: 0, max_notes=2))
    assert len(envelope.experience_nodes) == 2 and envelope.truncated
    assert envelope.matched_node_id in {n.node_id for n in envelope.experience_nodes}


def test_pool_dimension_mismatch_is_typed(world):
    scope, nodes, engrams = world
    search = resolve_search(nodes, engrams, policy_kernel())
    with pytest.raises(DimensionMismatch):
        search.pool_candidates(scope, np.ones(DIM + 1), tokenize("connection"))


def test_pool_reports_actual_rrf_components_and_value(world):
    scope, nodes, engrams = world
    p = processor(nodes, engrams)
    envelope = p.resolve_envelope(scope, "connection pool timeout", budget=context_budget(6000))
    score = envelope.retrieval_score
    candidate = p.last_hybrid
    assert score == candidate.score_for(envelope.matched_node_id)
    assert p.last_match.score == score["value"] == envelope.match_score
    assert score["value"] == pytest.approx(sum(1 / (60 + c["rank"]) for c in score["components"]))
    for component in score["components"]:
        pairs = candidate.dense if component["method"] == "dense_inner_product" else candidate.lexical
        assert pairs[component["rank"] - 1] == (envelope.matched_node_id, component["value"])


def test_lexical_only_score_never_fabricates_a_dense_component():
    from cognition.engram_query.hybrid import HybridCandidates
    candidates = HybridCandidates(lexical=[("claim", 2.5)], records={"claim": {}})
    assert candidates.score_for("claim") == {
        "method": "reciprocal_rank_fusion", "value": 1 / 61,
        "parameters": {"k": 60},
        "components": [{"method": "bm25", "value": 2.5, "rank": 1}]}
