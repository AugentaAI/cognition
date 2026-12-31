"""Test phrase channels retrieval with synthetic records."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest
from sample_readers import sample_corpus
from cognition.engram_query import policy_kernel
from cognition.engram_query.evidence import EvidenceBudget
from cognition.engram_query.phrase_channels import (Constraint, LocalPhraseChannels,
                                                    ShadowReport, observe,
                                                    query_constraints, resolve_channels)
from cognition.engram_query.processor import EngramInducedQueryProcessor

DIM = 8
ASKED = datetime(2026, 10, 12, 10, 0, tzinfo=timezone.utc)


def _axis(i: int, wobble: float = 0.0) -> list:
    v = np.zeros(DIM)
    v[i] = 1.0
    v[(i + 1) % DIM] = wobble
    return list(v / np.linalg.norm(v))


#: node -> (engram or None, embedding, claim). e1 is where the query lands; n4 and n6 say the
#: same PR number outside it, n6 in no engram at all (not folded yet).
NODES = {
    "n1": ("e1", _axis(0), "Merged PR #42, which fixes the token cap."),
    "n2": ("e1", _axis(0, 0.2), "Updated the cap on 2026-10-03."),
    "n3": ("e1", _axis(0, 0.3), "Raised the editor memory limit to 512 MiB."),
    "n4": ("e2", _axis(3), "PR #42 updated examples/drawing-app/src/app.py."),
    "n5": ("e2", _axis(3, 0.2), "The example program reads examples/drawing-app/src/config.py at start."),
    "n6": (None, _axis(5), "Reviewed PR #42."),
    "n7": ("e1", _axis(0, 0.4), "Nothing here names a thing the query asks about."),
}


def _record(node_id: str) -> dict:
    _engram, embedding, text = NODES[node_id]
    return {"id": node_id, "node_id": node_id, "text": text,
            "timestamp": "2026-10-04T12:00:00Z", "members": ["user"], "metadata": {},
            "embedding": [float(x) for x in embedding], "scope": "unused"}


class FixedEmbedder:
    def __init__(self, vector):
        self.vector = np.asarray(vector, dtype=np.float32)

    def embed(self, text):
        return self.vector


@pytest.fixture
def world():
    scope, nodes, engrams = sample_corpus(NODES, _record)
    nodes.annotate(scope, [n for n in NODES if n != "n7"])
    return scope, nodes, engrams


def _processor(nodes, engrams, *, phrases=True):
    return EngramInducedQueryProcessor(
        embedder=FixedEmbedder(_axis(0)), kernel=policy_kernel(), nodes=nodes, engrams=engrams,
        phrases=resolve_channels(nodes) if phrases else None)


def _budget(max_notes: int) -> EvidenceBudget:
    return EvidenceBudget(limit_tokens=10**6, note_cost=lambda n: 1, fixed_cost=lambda e: 0,
                          recent_m=0, max_notes=max_notes)


# ------------------------------------------------------------------ the query side

def test_the_query_side_spells_constraints_the_way_the_write_side_stores_them():
    query = "Why did PR #42 fail on 2026-10-03 at 512 MiB in examples/drawing-app/src?"
    constraints = query_constraints(query, ASKED)
    from cognition.phrases import annotate_rule
    written = {(r.type, r.value_norm) for r in annotate_rule(query, ASKED)}
    assert {(c.channel, c.value) for c in constraints} == written
    assert [c.i for c in constraints] == list(range(len(constraints)))
    by_channel = {c.channel: c for c in constraints}
    assert by_channel["identifier"].value == "gh:42"
    assert by_channel["quantity"].num == 512 * 2**20
    assert by_channel["time"].t_from == datetime(2026, 10, 3, tzinfo=timezone.utc)


def test_relative_time_needs_an_anchor_and_duplicates_collapse():
    assert [c.channel for c in query_constraints("what broke yesterday?")] == []
    yesterday = query_constraints("what broke yesterday?", ASKED)
    assert [(c.channel, c.value) for c in yesterday] == [("time", "time:2026-10-11")]
    assert len(query_constraints("PR #42 and again PR #42", ASKED)) == 1


def test_each_predicate_matches_what_it_says():
    ident = Constraint(0, "identifier", "gh:42")
    assert ident.matches({"type": "identifier", "value_norm": "gh:42"})
    assert not ident.matches({"type": "identifier", "value_norm": "gh:420"})
    path = Constraint(0, "location", "path:examples/drawing-app")
    assert path.prefix == "path:examples/drawing-app/%"
    assert path.matches({"type": "location", "value_norm": "path:examples/drawing-app/src/app.py"})
    assert not path.matches({"type": "location", "value_norm": "path:examples/drawing-app-v2"})
    assert Constraint(0, "location", "env:prod").prefix is None
    assert Constraint(0, "location", "path:a_b%c").prefix == "path:a\\_b\\%c/%"
    day = Constraint(0, "time", "time:2026-10-03", datetime(2026, 10, 3, tzinfo=timezone.utc),
                     datetime(2026, 10, 4, tzinfo=timezone.utc))
    assert day.matches({"type": "time", "t_from": "2026-10-03T12:00:00Z",
                        "t_to": "2026-10-03T13:00:00Z"})
    assert not day.matches({"type": "time", "t_from": "2026-10-04T00:00:00Z",
                            "t_to": "2026-10-05T00:00:00Z"})                # touching is not overlap
    size = Constraint(0, "quantity", "qty:bytes", num=512.0)
    assert size.matches({"type": "quantity", "value_norm": "qty:bytes", "num_value": 515.0})
    assert not size.matches({"type": "quantity", "value_norm": "qty:bytes", "num_value": 520.0})
    assert not size.matches({"type": "quantity", "value_norm": "qty:tokens", "num_value": 512.0})


# ------------------------------------------------------------------ the read side

def test_hits_per_constraint(world):
    scope, nodes, _engrams = world
    channels = resolve_channels(nodes)
    assert isinstance(channels, LocalPhraseChannels)
    constraints = query_constraints(
        "PR #42 on 2026-10-03, 512 MiB, examples/drawing-app/src", ASKED)
    found, totals = channels.hits(scope, constraints)
    by_channel = {c.channel: found.get(c.i, []) for c in constraints}
    assert by_channel == {"identifier": ["n1", "n4", "n6"], "time": ["n2"],
                          "quantity": ["n3"], "location": ["n4", "n5"]}
    capped, capped_totals = channels.hits(scope, constraints, limit=1)
    ident = next(c.i for c in constraints if c.channel == "identifier")
    # The read stops one past the limit, so it reports capped rather than how many there were.
    assert len(capped[ident]) == 1 and set(capped[ident]) <= {"n1", "n4", "n6"}
    assert capped_totals[ident] == 2


def test_a_node_whose_text_changed_matches_nothing(world):
    scope, nodes, _engrams = world
    nodes.upsert_nodes(scope, [{**_record("n6"), "text": "Rewritten with no identifier."}])
    found, _ = resolve_channels(nodes).hits(scope, query_constraints("PR #42", ASKED))
    assert found[0] == ["n1", "n4"]


# ------------------------------------------------------------------ the shadow through the processor

def test_the_shadow_reports_what_the_identifier_channel_would_add(world):
    scope, nodes, engrams = world
    processor = _processor(nodes, engrams)
    envelope = processor.resolve_envelope(scope, "What did PR #42 change?",
                                          budget=_budget(1), asked_at=ASKED)
    assert [n.node_id for n in envelope.experience_nodes] == ["n1"]
    report = processor.last_phrases
    assert report.error is None and report.constraints == {"identifier": 1}
    # n1 served; n4 (another engram) and n6 (no engram yet) are what the channel would add.
    assert report.hits["identifier"] == {"delivered": 1, "outside": 2}
    assert report.delivered_states["identifier"] == {"match": 1}


def test_a_budget_cut_shows_as_engram_and_delivered_notes_get_a_tri_state(world):
    scope, nodes, engrams = world
    processor = _processor(nodes, engrams)
    envelope = processor.resolve_envelope(scope, "the 512 MiB limit", budget=_budget(4),
                                          asked_at=ASKED)
    delivered = {n.node_id for n in envelope.experience_nodes}
    assert delivered == {"n1", "n2", "n3", "n7"}
    report = processor.last_phrases
    assert report.hits["quantity"] == {"delivered": 1}
    # n3 matches; n1 and n2 were covered and say no; n7 was never annotated.
    assert report.delivered_states["quantity"] == {"match": 1, "mismatch": 2, "unknown": 1}
    cut = processor.resolve_envelope(scope, "the 512 MiB limit", budget=_budget(1),
                                     asked_at=ASKED)
    assert [n.node_id for n in cut.experience_nodes] == ["n1"]
    assert processor.last_phrases.hits["quantity"] == {"engram": 1}       # held, then cut


def test_the_served_envelope_is_identical_with_the_shadow_on_and_off(world):
    scope, nodes, engrams = world
    query = "What did PR #42 change on 2026-10-03?"
    on = _processor(nodes, engrams).resolve_envelope(scope, query, budget=_budget(3),
                                                     asked_at=ASKED)
    off_processor = _processor(nodes, engrams, phrases=False)
    off = off_processor.resolve_envelope(scope, query, budget=_budget(3), asked_at=ASKED)
    assert on == off and off_processor.last_phrases is None


def test_an_unconstrained_query_reads_nothing(world):
    scope, nodes, engrams = world
    processor = _processor(nodes, engrams)
    processor.resolve_envelope(scope, "how does the cap work", budget=_budget(2), asked_at=ASKED)
    assert not processor.last_phrases.constrained and processor.last_phrases.hits == {}


def test_a_failing_phrase_read_never_fails_the_recall(world):
    scope, nodes, engrams = world

    class Broken:
        name = "broken"

        def hits(self, *args, **kwargs):
            raise RuntimeError("the index is gone")

    processor = _processor(nodes, engrams)
    processor.phrases = Broken()
    envelope = processor.resolve_envelope(scope, "PR #42", budget=_budget(2), asked_at=ASKED)
    assert envelope.experience_nodes and processor.last_phrases.error == "RuntimeError"


def test_observe_alone_never_raises():
    class Exploding:
        def hits(self, *a, **k):
            return {0: ["x"]}, {0: 1}

        def delivered(self, *a, **k):
            raise ValueError("boom")

    report = observe(Exploding(), "s", [Constraint(0, "identifier", "gh:1")],
                     member_ids=[], delivered_ids=["x"])
    assert report.error == "ValueError"
    assert observe(None, "s", [Constraint(0, "identifier", "gh:1")],
                   member_ids=[], delivered_ids=[]) == ShadowReport()
