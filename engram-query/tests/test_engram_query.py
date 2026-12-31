"""End-to-end envelope retrieval with deterministic embeddings."""
import pytest
from sample_readers import Nodes, Engrams

from cognition.engram_query import (
    AlphaBlendedSimilarityKernel,
    ContextEnvelope,
    EngramInducedQueryProcessor,
    active_experience_nodes,
    resolve_embedder,
)

SCOPE = "org1:ns1"


@pytest.fixture
def scope_root():
    """Two living engrams and one forgotten engram."""
    nodes, engrams = Nodes(), Engrams()
    embedder = resolve_embedder({"kind": "deterministic"})

    def node(node_id, text, members, frame, metadata):
        vec = embedder.embed(text)
        nodes.records[node_id] = {
            "node_id": node_id, "text": text, "timestamp": "2026-01-01T00:00:00Z",
            "members": members, "frame": frame, "metadata": metadata,
            "embedding": vec.tolist(),
        }

    node("n1", "installed the sample drawing app",
         members=["raw-evt-7"], frame={"class": "procedural"}, metadata={"turn": 3})
    node("n2", "fixed the failing pytest suite in the engine",
         members=["raw-evt-9"], frame={"class": "episodic"}, metadata={"turn": 5})
    node("n3", "an old abandoned idea nobody should match",
         members=["raw-evt-1"], frame={}, metadata={})

    instant = "2026-01-01T00:00:00Z"
    for eid, nid in (("e001", "n1"), ("e002", "n2"), ("e003", "n3")):
        forgotten = eid == "e003"
        engrams.add(SCOPE, eid, [nid], status="forgotten" if forgotten else "active",
                    summary=f"summary for {eid}", born_t=instant, memory_class="procedural",
                    contradiction=False, quality_verdict="good")
        engrams.history[SCOPE, eid] = ([
            {"t": instant, "engram_id": eid, "kind": "forgotten" if forgotten else "born",
             "detail": nid, "stage": "lineage", "members_before": 0, "members_after": 0,
             "strength": 0.0}], [[instant, 0.0 if forgotten else 1.0]])
    return nodes, engrams


def _processor(scope_root, alpha=0.5):
    nodes, engrams = scope_root
    return EngramInducedQueryProcessor(
        embedder=resolve_embedder({"kind": "deterministic"}),
        kernel=AlphaBlendedSimilarityKernel(alpha=alpha),
        nodes=nodes, engrams=engrams,
    )


def test_build_uses_supplied_readers(scope_root):
    from types import SimpleNamespace

    nodes, engrams = scope_root
    processor = EngramInducedQueryProcessor.build(
        kernel=AlphaBlendedSimilarityKernel(alpha=0.5),
        embedder_spec={"kind": "deterministic"},
        stores=SimpleNamespace(experience_nodes=nodes, engrams=engrams),
    )
    result = processor.resolve_envelope(SCOPE, "installed the sample drawing app")
    assert result.matched_node_id == "n1"


def test_active_experience_nodes_excludes_forgotten_engrams(scope_root):
    candidates = active_experience_nodes(SCOPE, *scope_root)
    node_ids = {n["node_id"] for n in candidates}
    assert node_ids == {"n1", "n2"}          # n3 belongs only to the forgotten e003


def test_resolve_envelope_matches_the_right_engram(scope_root):
    proc = _processor(scope_root)
    envelope = proc.resolve_envelope(SCOPE, "installed the sample drawing app")

    assert isinstance(envelope, ContextEnvelope)
    assert envelope.matched_node_id == "n1"

    engram = envelope.engram
    assert engram.engram_id == "e001"
    assert engram.born_t == "2026-01-01T00:00:00Z"
    assert engram.summary == "summary for e001"
    assert engram.memory_class == "procedural"
    assert engram.contradiction is False
    assert engram.quality_verdict == "good"
    # changelog/strength_history: ledger-only fields, absent from the engram record itself.
    assert engram.changelog == [
        {"t": "2026-01-01T00:00:00Z", "engram_id": "e001", "kind": "born", "detail": "n1",
         "stage": "lineage", "members_before": 0, "members_after": 0, "strength": 0.0},
    ]
    assert engram.strength_history == [["2026-01-01T00:00:00Z", 1.0]]

    assert [n.node_id for n in envelope.experience_nodes] == ["n1"]
    node = envelope.experience_nodes[0]
    assert node.text == "installed the sample drawing app"
    assert node.timestamp == "2026-01-01T00:00:00Z"
    assert node.members == ["raw-evt-7"]
    assert node.frame == {"class": "procedural"}
    assert node.metadata == {"turn": 3}


def test_the_stage_seam_brackets_embed_search_and_gather(scope_root):
    from contextlib import contextmanager

    events = []

    @contextmanager
    def recorder(label):
        events.append(f"enter:{label}")
        yield
        events.append(f"exit:{label}")

    proc = _processor(scope_root)
    proc.stage = recorder
    proc.resolve_envelope(SCOPE, "installed the sample drawing app")
    assert events == ["enter:embed", "exit:embed", "enter:search", "exit:search",
                      "enter:gather", "exit:gather"]


def test_the_default_stage_is_a_no_op(scope_root):
    proc = _processor(scope_root)
    assert proc.resolve_envelope(SCOPE, "installed the sample drawing app") is not None


def test_process_requires_an_answerer(scope_root):
    proc = _processor(scope_root)
    with pytest.raises(ValueError):
        proc.process(SCOPE, "installed the sample drawing app")


def test_process_calls_the_injected_answerer(scope_root):
    class EchoAnswerer:
        def answer(self, query, envelope):
            return f"[{envelope.engram.engram_id}] {query}"

    proc = _processor(scope_root)
    proc.answerer = EchoAnswerer()
    answer, envelope = proc.process(SCOPE, "fixed the failing pytest suite in the engine")

    assert envelope.engram.engram_id == "e002"
    assert answer == "[e002] fixed the failing pytest suite in the engine"
