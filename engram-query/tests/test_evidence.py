"""Check both renderers against the same bounded evidence set."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from cognition.engram_query import (CONTENT_V3, POLICY_ALPHA, EngramInducedQueryProcessor,
                                    EvidenceBudget, EvidenceOverBudget, InProcessSearch,
                                    answer_prompt_budget, bound_envelope, build_context_envelope,
                                    content_blocks, content_meta, context_budget,
                                    estimate_tokens, policy_kernel, render_messages)
from cognition.engram_query.evidence import priority_order

SCOPE = "org1:ws1"
BASE = datetime(2026, 9, 1, tzinfo=timezone.utc)


def _record(i, text=None, embedding=None, day=None):
    return {"node_id": f"n{i:04d}", "id": f"n{i:04d}",
            "text": text if text is not None else f"note {i} about the deploy pipeline",
            "timestamp": (BASE + timedelta(days=day if day is not None else i)).isoformat()
            .replace("+00:00", "Z"),
            "members": ["user-1"], "frame": {"class": "episodic"}, "metadata": {"src": "cc"},
            "embedding": embedding}


def _engram(engram_id="e001", summary="How the team deploys the container app."):
    return {"engram_id": engram_id, "born_t": "2026-09-01T00:00:00Z", "summary": summary,
            "memory_class": "procedural"}


def _envelope(records, matched="n0000", summary="How the team deploys the container app."):
    return build_context_envelope("how do we deploy?", matched, 0.9, _engram(summary=summary),
                                  [], [], records)


def _flat(limit, cost=10, fixed=0, **kw):
    """A budget where every note costs `cost` and the fixed blocks cost `fixed`."""
    return EvidenceBudget(limit_tokens=limit, note_cost=lambda n: cost,
                          fixed_cost=lambda e: fixed, **kw)


# ================================================================================== selection
def test_without_pressure_every_member_is_kept_and_nothing_is_truncated():
    envelope = _envelope([_record(i) for i in range(5)])
    bounded = bound_envelope(envelope, None, _flat(1000))
    assert [n.node_id for n in bounded.experience_nodes] == [f"n{i:04d}" for i in range(5)]
    assert bounded.total_members == 5 and not bounded.truncated
    assert bounded.estimated_tokens == 50


def test_the_matched_note_is_kept_even_when_it_ranks_last_and_is_oldest():
    records = [_record(i) for i in range(30)]
    envelope = _envelope(records, matched="n0000")
    ranked = [f"n{i:04d}" for i in range(29, -1, -1)]               # n0000 ranked last
    bounded = bound_envelope(envelope, ranked, _flat(30, recent_m=0))
    assert [n.node_id for n in bounded.experience_nodes] == ["n0000", "n0028", "n0029"]
    assert bounded.truncated and bounded.total_members == 30


def test_the_newest_notes_come_before_the_ranking():
    """`recent_m` exists so "what is top of mind?" still reaches recent work that the
    question's wording does not resemble."""
    records = [_record(i) for i in range(20)]
    ranked = [f"n{i:04d}" for i in range(20)]                       # oldest ranked best
    bounded = bound_envelope(_envelope(records, matched="n0005"), ranked, _flat(60, recent_m=3))
    kept = {n.node_id for n in bounded.experience_nodes}
    assert kept == {"n0005", "n0019", "n0018", "n0017", "n0000", "n0001"}


def test_undated_notes_are_never_counted_as_recent():
    records = [_record(i) for i in range(4)] + [dict(_record(9), timestamp="not a date")]
    order = priority_order(_envelope(records, matched="n0000"), [], recent_m=2)
    assert [n.node_id for n in order][:3] == ["n0000", "n0003", "n0002"]


def test_first_fit_skips_a_note_that_does_not_fit_and_keeps_shorter_ones():
    records = [_record(0, text="short"), _record(1, text="x" * 3000), _record(2, text="tiny")]
    budget = EvidenceBudget(limit_tokens=30, note_cost=lambda n: estimate_tokens(n.text),
                            fixed_cost=lambda e: 0, recent_m=0)
    bounded = bound_envelope(_envelope(records), ["n0000", "n0001", "n0002"], budget)
    assert [n.node_id for n in bounded.experience_nodes] == ["n0000", "n0002"]


def test_max_notes_caps_the_count_independently_of_tokens():
    bounded = bound_envelope(_envelope([_record(i) for i in range(10)]), None,
                             _flat(10_000, max_notes=4))
    assert len(bounded.experience_nodes) == 4


def test_the_smallest_set_that_does_not_fit_is_refused_before_anything_is_sent():
    with pytest.raises(EvidenceOverBudget, match="matched note"):
        bound_envelope(_envelope([_record(0)]), None, _flat(15, cost=10, fixed=10))
    with pytest.raises(EvidenceOverBudget, match="fixed blocks"):
        bound_envelope(_envelope([_record(0)], matched="gone"), None, _flat(5, fixed=10))


def test_kept_notes_stay_in_engram_order():
    """Each projection sorts its own way (both oldest first); the envelope keeps member order."""
    records = [_record(i, day=10 - i) for i in range(6)]
    bounded = bound_envelope(_envelope(records, matched="n0003"), ["n0005", "n0001"],
                             _flat(30, recent_m=0))
    assert [n.node_id for n in bounded.experience_nodes] == ["n0001", "n0003", "n0005"]


# ================================================================================= the processor
class _Nodes:
    name = "fake"

    def __init__(self, records):
        self.records = records

    def read_all(self, scope):
        return [dict(r) for r in self.records]

    def read_index(self, scope):
        return [{"node_id": r["node_id"]} for r in self.records]

    def embedder_fingerprint(self, scope):
        return None


class _Engrams:
    name = "fake"

    def __init__(self, membership):
        self.membership = membership

    def living_engram_ids(self, scope):
        return list(self.membership)

    def get_engram(self, scope, engram_id):
        return dict(_engram(engram_id), id=engram_id) if engram_id in self.membership else None

    def is_living(self, engram):
        return True

    def member_node_ids(self, scope, engram_id):
        return list(self.membership.get(engram_id, []))

    def ledger_data(self, scope, engram_id):
        return [], []


class _Embedder:
    def __init__(self, vector):
        self.vector = vector

    def embed(self, text):
        return self.vector


@pytest.fixture
def world():
    rng = np.random.default_rng(483)
    dim = 32
    q = rng.normal(size=dim)
    q /= np.linalg.norm(q)
    records = []
    for i in range(40):
        v = rng.normal(size=dim)
        records.append(_record(i, embedding=(v / np.linalg.norm(v)).tolist()))
    membership = {"e001": [r["node_id"] for r in records]}
    nodes, engrams = _Nodes(records), _Engrams(membership)
    processor = EngramInducedQueryProcessor(
        embedder=_Embedder(q), kernel=policy_kernel(), nodes=nodes, engrams=engrams,
        search=InProcessSearch(nodes=nodes, engrams=engrams, alpha=POLICY_ALPHA))
    return processor, records, q


def test_without_a_budget_the_processor_keeps_every_member(world):
    processor, records, _ = world
    envelope = processor.resolve_envelope(SCOPE, "how do we deploy?")
    assert len(envelope.experience_nodes) == 40 and envelope.total_members is None


def test_with_a_budget_the_processor_keeps_the_match_and_the_most_similar(world):
    processor, records, q = world
    envelope = processor.resolve_envelope(SCOPE, "how do we deploy?",
                                          budget=_flat(60, recent_m=0))
    by_similarity = sorted(records, key=lambda r: (-float(np.dot(r["embedding"], q)),
                                                   r["node_id"]))
    expected = {envelope.matched_node_id} | {r["node_id"] for r in by_similarity[:6]}
    kept = {n.node_id for n in envelope.experience_nodes}
    assert envelope.matched_node_id in kept and kept <= expected and len(kept) == 6
    assert envelope.total_members == 40 and envelope.truncated


def test_a_bounded_envelope_never_contains_an_excluded_node(world):
    processor, _, _ = world
    first = processor.resolve_envelope(SCOPE, "q", budget=_flat(10_000))
    excluded = {first.matched_node_id}
    second = processor.resolve_envelope(SCOPE, "q", exclude_node_ids=excluded,
                                        budget=_flat(10_000))
    assert excluded.isdisjoint(n.node_id for n in second.experience_nodes)


# ======================================================================= the projections' budgets
@pytest.mark.parametrize("members,limit", [(150, 8_000), (2500, 32_000)])
def test_an_answer_prompt_stays_within_its_budget_however_large_the_engram(members, limit):
    records = [_record(i, text=f"note {i}: " + "the deploy used the blue slot and a canary. " * 8)
               for i in range(members)]
    envelope = _envelope(records, matched="n0007")
    bounded = bound_envelope(envelope, None, answer_prompt_budget("how do we deploy?", limit))
    rendered = render_messages("how do we deploy?", bounded)
    assert sum(estimate_tokens(m["content"]) for m in rendered) <= limit
    assert "note 7:" in rendered[1]["content"]
    assert bounded.truncated and bounded.total_members == members


def test_both_projections_keep_only_the_newest_history_entries():
    """Lineage and strength history grow with every fold pass; an old engram would otherwise
    spend a budget on its own history before a single note (`envelope.LINEAGE_CAP`)."""
    changelog = [{"t": f"2026-09-{(i % 28) + 1:02d}T00:00:00Z", "kind": "reinforced",
                  "members_before": i, "members_after": i + 1} for i in range(50)]
    history = [[f"t{i}", round(i / 50, 2)] for i in range(50)]
    envelope = build_context_envelope("q", "n0000", 0.9, _engram(), changelog, history,
                                      [_record(0)])
    prompt = render_messages("q", envelope)[1]["content"]
    assert "t49: " in prompt and "t30: " in prompt and "t29: " not in prompt
    lineage = [b for b in content_blocks(envelope) if b["type"] == "lineage"]
    assert len(lineage) == 20 and lineage[-1]["members_after"] == 50


def test_the_answer_budget_counts_the_fixed_blocks():
    envelope = _envelope([_record(0)])
    budget = answer_prompt_budget("how do we deploy?", 32_000)
    bare = render_messages("how do we deploy?", envelope)
    assert budget.fixed_cost(envelope) >= estimate_tokens(bare[0]["content"])


def test_a_context_payload_stays_within_its_budget_and_says_what_it_left_out():
    records = [_record(i, text=f"note {i}: " + "blue slot, canary, rollback. " * 6)
               for i in range(300)]
    bounded = bound_envelope(_envelope(records, matched="n0042"), None, context_budget(1500))
    blocks = content_blocks(bounded, CONTENT_V3)
    injected = [b["text"] for b in blocks if b["type"] in ("engram", "claim")]
    assert sum(estimate_tokens(t) for t in injected) <= 1500
    assert any(t.startswith("note 42:") for t in injected)
    meta = content_meta(bounded, CONTENT_V3)
    assert meta["claim_count"] == 300 and meta["claims_truncated"] is True
