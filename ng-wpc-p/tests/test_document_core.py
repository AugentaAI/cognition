"""The document processor end to end: node shape, the supersession contract, the two caches,
and what happens when a chunk fails.

Uses `IdentitySynthesizer` (no LLM, no network) except where a fake is needed to count calls or
to fail deliberately.
"""
import base64
import copy
import json
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import pytest

from cognition.ng_wpc_p import IdentitySynthesizer, LlmSynthesizer, WpcConfig
from cognition.ng_wpc_p.artifacts import LocalArtifactStore
from cognition.ng_wpc_p.document import (DocumentOptions, document_identity, document_prefix,
                                         process_document)
from cognition.ng_wpc_p.document.core import document_timestamp
from cognition.ng_wpc_p.document.payload import read_document_payload
from cognition.ng_wpc_p.segment import ClaimUnit
from cognition.ng_wpc_p.synthesizer import SynthesisResult, SynthesizedClaim

TEXT = ("The library keeps a catalog of every book in the reading room, including new "
        "arrivals and donations.\n\n"
        "To borrow a book, take it to the front desk and present a library card. The librarian "
        "prints a slip with the due date.\n\n"
        "On 2026-01-01 the library added a second book return box beside the main entrance, "
        "because the box near the station filled up every weekend.")


def test_custom_document_renderer_uses_live_evidence_and_bypasses_unattested_chunk_replay(tmp_path):
    visible = "The checkout workflow retries payment webhooks three times before alerting the operator."
    raw = experience({"path": "custom.md", "text": visible + "\n\nHidden marmalade secret is not rendered."})
    seen, posts = [], []
    def renderer(unit, context, prompt_version):
        seen.append(unit)
        return [{"role": "system", "content": "Return JSON claims."},
                {"role": "user", "content": visible}]
    def post(url, body, headers, timeout):
        posts.append(copy.deepcopy(body))
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"claims": [
            {"text": visible, "class": "semantic", "source_seqs": seen[-1].seqs},
            {"text": "Hidden marmalade secret", "class": "semantic", "source_seqs": seen[-1].seqs}],
            "dropped_as_noise": []})}}]}
    synth = LlmSynthesizer(endpoint="https://model.invalid/v1", api_key="offline", granularity="chunk",
                           prompt_version="doc-v1", render=renderer, _post=post, retries=0, parse_retries=0)
    assert synth.cacheable_synthesis_result is False
    class FinalOnlyCache(LocalArtifactStore):
        def load_payload(self, name):
            assert "wpc-doc-chunk-" not in name, "custom chunk replay lacks actual rendering evidence"
            return super().load_payload(name)
        def save_payload(self, name, payload):
            assert "wpc-doc-chunk-" not in name, "do not persist custom rendering evidence"
            return super().save_payload(name, payload)
    cache = FinalOnlyCache(tmp_path)
    cfg = WpcConfig(prompt_version="doc-v1", model="same-model", grounding="enforce")
    first = process_document(raw, synthesizer=synth, cfg=cfg, artifact_store=cache)
    assert len(first.nodes) == 1 and len(first.rejected) == 1 and len(posts) == 1
    assert first.nodes[0]["text"] == visible
    assert all("marmalade" not in body["messages"][1]["content"].lower() for body in posts)
    # A different whole-document revision cannot recover evidence from a
    # discarded chunk artifact: it safely reruns this custom renderer.
    changed = copy.deepcopy(raw)
    changed["receivedAt"] = "2026-09-21T10:00:00Z"
    second = process_document(changed, synthesizer=synth, cfg=cfg, artifact_store=cache)
    assert not second.from_cache and len(posts) == 2 and len(second.rejected) == 1
    cached = process_document(changed, synthesizer=synth, cfg=cfg, artifact_store=cache)
    assert cached.from_cache and cached.nodes == second.nodes and len(posts) == 2
    assert not list(tmp_path.rglob("wpc-doc-chunk-*.json"))


def test_declared_custom_document_evidence_seam_preserves_chunk_cache_replay(tmp_path):
    visible = "The checkout workflow retries payment webhooks three times before alerting the operator."
    raw = experience({"path": "custom-replay.md", "text": visible})
    seen, posts = [], []
    def renderer(unit, context, prompt_version):
        seen.append(unit)
        return [{"role": "user", "content": visible}]
    renderer.source_text = lambda unit: visible
    def post(url, body, headers, timeout):
        posts.append(copy.deepcopy(body))
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"claims": [
            {"text": visible, "class": "semantic", "source_seqs": seen[-1].seqs}], "dropped_as_noise": []})}}]}
    synth = LlmSynthesizer(endpoint="https://model.invalid/v1", api_key="offline", granularity="chunk",
                           prompt_version="doc-v1", render=renderer, _post=post, retries=0, parse_retries=0)
    assert synth.cacheable_synthesis_result is True
    cache, cfg = LocalArtifactStore(tmp_path), WpcConfig(prompt_version="doc-v1", model="same-model", grounding="enforce")
    first = process_document(raw, synthesizer=synth, cfg=cfg, artifact_store=cache)
    changed = copy.deepcopy(raw)
    changed["receivedAt"] = "2026-09-21T10:00:00Z"
    second = process_document(changed, synthesizer=synth, cfg=cfg, artifact_store=cache)
    assert len(posts) == 1 and len(first.nodes) == len(second.nodes) == 1
    assert not second.from_cache and not second.ungrounded
    assert list(tmp_path.rglob("wpc-doc-chunk-*.json"))
    for path in tmp_path.rglob("wpc-doc-chunk-*.json"):
        assert "attestation_text" not in json.loads(path.read_text())

CFG = WpcConfig(prompt_version="doc-v1", model="identity-stub", processor_name="doc-wpc-p")


def experience(data=None, *, etype="doc", sid="sess-1", received="2026-09-20T10:00:00Z") -> dict:
    return {
        "v": 2, "receivedAt": received, "connectorId": "conn-1", "connectorRevision": 4,
        "org": "org_1", "workspace": "ws_1",
        "routing": {"connectorId": "conn-1", "revision": 4, "orgId": "org_1",
                    "workspaceId": "ws_1", "kind": "agent", "direction": "inbound",
                    "name": "Claude Code", "caller": {"userId": "user_9"}},
        "src": "claude-code", "sid": sid, "proj": "demo", "type": etype,
        "data": {"path": "notes/library.md", "text": TEXT} if data is None else data,
    }


@dataclass
class _ClaimsPerChunk:
    """Emits exactly `n` distinct claims per chunk. `IdentitySynthesizer` emits one, so a shrink
    test built on it would assert 0 == 0."""

    n: int
    calls: int = 0
    lock: object = field(default_factory=threading.Lock)

    backend = "fake"
    granularity = "chunk"

    def synthesize(self, unit: ClaimUnit, context=()) -> SynthesisResult:
        with self.lock:
            self.calls += 1
        base = unit.joined_text()
        return SynthesisResult(claims=[
            SynthesizedClaim(text=f"{base} (claim {i})", cls="semantic",
                             source_seqs=list(unit.seqs))
            for i in range(self.n)])


@dataclass
class _Empty:
    """Answers every chunk with no claims, carrying the given `empty` verdict."""

    empty: Optional[str]
    calls: int = 0

    backend = "fake"
    granularity = "chunk"

    def synthesize(self, unit: ClaimUnit, context=()) -> SynthesisResult:
        self.calls += 1
        return SynthesisResult(claims=[], empty=self.empty)


@dataclass
class _EmptyAt:
    """One claim per chunk, except chunk `index` (1-based by first seq order), which comes back
    empty and unexplained."""

    index: int
    seen: int = 0

    backend = "fake"
    granularity = "chunk"

    def synthesize(self, unit: ClaimUnit, context=()) -> SynthesisResult:
        self.seen += 1
        if self.seen == self.index:
            return SynthesisResult(claims=[], empty="unexplained")
        return SynthesisResult(claims=[SynthesizedClaim(text=unit.joined_text(), cls="semantic",
                                                        source_seqs=list(unit.seqs))])


@dataclass
class _FailsChunk:
    """Fails chunk `index` on its first call only -- a provider blip, which is what the retry
    and the per-chunk cache exist for."""

    index: int
    seen: List[int] = field(default_factory=list)
    calls: int = 0
    lock: object = field(default_factory=threading.Lock)

    backend = "fake"
    granularity = "chunk"

    def synthesize(self, unit: ClaimUnit, context=()) -> SynthesisResult:
        with self.lock:
            self.calls += 1
            first = unit.min_seq
            failing = first == self.index and first not in self.seen
            self.seen.append(first)
        if failing:
            raise RuntimeError("provider returned 503")
        return SynthesisResult(claims=[SynthesizedClaim(text=unit.joined_text(), cls="semantic",
                                                        source_seqs=list(unit.seqs))])


class TestNodeShape:
    def test_a_document_produces_valid_nodes(self):
        result = process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG)
        assert result.nodes and not result.rejected
        assert result.document.decode == "ok"

    def test_ids_are_prefix_chunk_and_claim_ordinal(self):
        result = process_document(experience(), synthesizer=_ClaimsPerChunk(2), cfg=CFG,
                                  options=DocumentOptions(chunk_chars=120))
        prefix = document_prefix("claude-code", "sess-1", "notes_library.md-" )
        assert all(n["node_id"].startswith("claude-code:sess-1:doc:notes_library.md-")
                   for n in result.nodes)
        assert all("#" in n["node_id"].rsplit(":", 1)[-1] for n in result.nodes)
        assert prefix  # the helper composes the same shape the result owns

    def test_the_frame_says_document_not_trajectory(self):
        """`class_posterior` routes on modality: calling a paragraph "agent-trajectory" would
        type it by turn structure instead of its own surface cues."""
        node = process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG).nodes[0]
        assert node["frame"]["modality"] == "doc"
        assert node["frame"]["role"] == "document"
        assert node["frame"]["terminal_state"] == ""
        assert "tools" not in node["frame"]

    def test_a_config_file_carries_the_config_modality(self):
        exp = experience({"path": "pyproject.toml", "text": "requires-python = 3.14\n\nstrict = true"})
        node = process_document(exp, synthesizer=IdentitySynthesizer(), cfg=CFG).nodes[0]
        assert node["frame"]["modality"] == "config"

    def test_provenance_names_the_document_processor(self):
        node = process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG).nodes[0]
        provenance = node["frame"]["provenance"]
        assert provenance["processor"] == "doc-wpc-p"
        assert provenance["prompt_version"] == "doc-v1"
        assert provenance["granularity"] == "chunk"
        assert provenance["source_seqs"]          # validate rejects an empty list

    def test_metadata_carries_attribution_and_the_document_block(self):
        node = process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG).nodes[0]
        assert node["metadata"]["org"] == "org_1" and node["metadata"]["workspace"] == "ws_1"
        assert node["metadata"]["connectorId"] == "conn-1"
        assert node["metadata"]["connectorName"] == "Claude Code"
        assert node["metadata"]["unit_kind"] == "document"
        assert node["metadata"]["document"]["format"] == "text"
        assert node["metadata"]["document"]["chunk"] == 0

    def test_members_credit_the_human_caller(self):
        node = process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG).nodes[0]
        assert node["members"] == ["user_9"]

    def test_pages_reach_the_node_metadata(self):
        from test_document_decode import _pdf_with_text

        blob = base64.b64encode(_pdf_with_text("Page one states the deploy rule.",
                                               "Page two states the rollback rule.")).decode()
        exp = experience({"filename": "runbook.pdf", "encoding": "base64", "content": blob})
        result = process_document(exp, synthesizer=IdentitySynthesizer(), cfg=CFG)
        assert result.document.format == "pdf" and result.document.pages == 2
        assert any("page" in n["metadata"]["document"] for n in result.nodes)

    def test_pptx_citations_follow_presentation_order_and_keep_empty_pages(self):
        from test_document_formats import slides
        blob = base64.b64encode(slides("Third slide explains the process for returning a book that someone else wants to read.", "First slide explains how to borrow a book with a valid library card from the desk.", "", order=[1, 2, 0])).decode()
        result = process_document(experience({"filename": "policy.pptx", "encoding": "base64", "content": blob}),
                                  synthesizer=IdentitySynthesizer(), cfg=CFG,
                                  options=DocumentOptions(chunk_chars=120))
        assert result.document.pages == 3
        assert [n["metadata"]["document"]["page"] for n in result.nodes] == [1, 3]
        assert [n["frame"]["provenance"]["source_seqs"] for n in result.nodes] == [[1], [2]]
        assert "First" in result.nodes[0]["text"] and "Third" in result.nodes[1]["text"]

    @pytest.mark.parametrize("fmt", ["docx", "eml", "html"])
    def test_new_formats_keep_paragraph_citations(self, fmt):
        from test_document_formats import word, email, MIMES
        text = "The library receives a new box of books every week when the courier visits the reading room.\n\nThe librarian enters the titles into the catalog before putting the books on the shelves."
        blob = {"docx": lambda: word(*text.split("\n\n")), "eml": lambda: email(plain=text),
                "html": lambda: ("<main><p>" + text.replace("\n\n", "</p><p>") + "</p></main>").encode()}[fmt]()
        result = process_document(experience({"encoding": "base64", "content": base64.b64encode(blob).decode(),
                                              "mediaType": MIMES[fmt]}), synthesizer=IdentitySynthesizer(), cfg=CFG,
                                  options=DocumentOptions(chunk_chars=120))
        assert result.document.decode == "ok" and result.document.format == fmt
        # Email's retained headers form their own paragraphs: over this 120-char budget, d2 splits
        # the header block at a line instead of cutting its middle out.
        count = 4 if fmt == "eml" else 2
        assert [n["frame"]["provenance"]["source_seqs"] for n in result.nodes] == [[i] for i in range(1, count + 1)]


class TestTimestamp:
    def test_the_producer_ts_wins(self):
        exp = experience({"text": TEXT, "ts": "2026-01-02T03:04:05Z"})
        node = process_document(exp, synthesizer=IdentitySynthesizer(), cfg=CFG).nodes[0]
        assert node["timestamp"] == "2026-01-02T03:04:05Z"

    def test_received_at_is_the_fallback(self):
        node = process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG).nodes[0]
        assert node["timestamp"] == "2026-09-20T10:00:00Z"

    def test_neither_is_a_loud_failure_not_a_timeless_node(self):
        """Reject a document that cannot supply timestamps for its nodes."""
        exp = experience(received=None)
        with pytest.raises(ValueError, match="receivedAt"):
            document_timestamp(read_document_payload(exp["data"]), exp)


class TestSupersession:
    def test_a_document_owns_exactly_one_prefix(self):
        result = process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG,
                                  options=DocumentOptions(chunk_chars=120))
        assert len(result.owned_unit_prefixes) == 1
        assert result.units >= 1
        assert all(n["node_id"].startswith(result.owned_unit_prefixes[0]) for n in result.nodes)

    def test_the_prefix_ends_with_a_separator(self):
        """Without it, a document keyed `notes` would own the stored nodes of one keyed
        `notes2` and retract them on every replay."""
        assert document_prefix("src", "sid", "notes").endswith(":")
        assert not document_prefix("src", "sid", "notes2").startswith(
            document_prefix("src", "sid", "notes"))

    def test_a_shrinking_document_marks_the_extra_nodes_stale(self):
        big = process_document(experience(), synthesizer=_ClaimsPerChunk(3), cfg=CFG)
        small = process_document(experience(), synthesizer=_ClaimsPerChunk(1), cfg=CFG)
        stored = [n["node_id"] for n in big.nodes]
        stale = small.stale_node_ids(stored)
        assert stale and set(stale).isdisjoint({n["node_id"] for n in small.nodes})
        assert set(stale) < set(stored)

    def test_a_growing_document_retracts_nothing(self):
        small = process_document(experience(), synthesizer=_ClaimsPerChunk(1), cfg=CFG)
        big = process_document(experience(), synthesizer=_ClaimsPerChunk(3), cfg=CFG)
        assert big.stale_node_ids([n["node_id"] for n in small.nodes]) == []

    def test_a_re_chunked_document_still_supersedes_its_whole_id_space(self):
        """The case per-chunk prefixes would get wrong: different chunking, same document."""
        first = process_document(experience(), synthesizer=_ClaimsPerChunk(1), cfg=CFG,
                                 options=DocumentOptions(chunk_chars=120))
        second = process_document(experience(), synthesizer=_ClaimsPerChunk(1), cfg=CFG,
                                  options=DocumentOptions(chunk_chars=100000))
        stored = [n["node_id"] for n in first.nodes]
        assert len(second.nodes) < len(stored)
        assert set(second.stale_node_ids(stored)) == set(stored) - {n["node_id"] for n in second.nodes}

    def test_a_document_with_a_different_key_owns_a_different_space(self):
        a = process_document(experience({"path": "a.md", "text": TEXT}),
                             synthesizer=IdentitySynthesizer(), cfg=CFG)
        b = process_document(experience({"path": "b.md", "text": TEXT}),
                             synthesizer=IdentitySynthesizer(), cfg=CFG)
        assert b.stale_node_ids([n["node_id"] for n in a.nodes]) == []

    def test_a_trajectory_id_cannot_fall_under_a_document_prefix(self):
        """A trajectory prefix's third segment is always `{min}-{max}` digits, so the literal
        `doc` segment cannot collide."""
        from cognition.ng_wpc_p.core import unit_id_prefix
        trajectory = unit_id_prefix("claude-code", "sess-1", ClaimUnit(kind="user", events=[{"seq": 1}]))
        assert not trajectory.startswith(document_prefix("claude-code", "sess-1", "notes.md"))

    def test_experience_id_is_document_shaped(self):
        exp = experience({"path": "notes.md", "text": TEXT})
        assert document_identity(exp).experience_id == "sess-1:doc:notes.md"


class TestDecodeOutcomes:
    @pytest.mark.parametrize("data,expected", [
        ({"kind": "agent-memory"}, "unsupported_format"),
        ({"encoding": "base64", "content": "UEsDBA==", "filename": "a.docx"}, "unreadable"),
        ({"text": "   "}, "no_text"),
        ({"encoding": "base64", "content": "bm90IGEgcGRm", "filename": "a.pdf"}, "unreadable"),
    ])
    def test_an_unreadable_document_is_recorded_not_raised(self, data, expected):
        result = process_document(experience(data), synthesizer=IdentitySynthesizer(), cfg=CFG)
        assert result.document.decode == expected
        assert result.nodes == [] and result.warnings

    def test_an_unreadable_document_owns_no_prefix(self):
        """We could not read these bytes, so we do not KNOW the nodes an earlier readable
        version produced are stale -- retracting them would delete good memory because a
        producer shipped one bad revision."""
        result = process_document(experience({"kind": "agent-memory"}),
                                  synthesizer=IdentitySynthesizer(), cfg=CFG)
        assert result.owned_unit_prefixes == []
        assert result.stale_node_ids(["claude-code:sess-1:doc:x:0#0"]) == []

    def test_corrupt_base64_is_recorded_too(self):
        result = process_document(experience({"encoding": "base64", "content": "!!!"}),
                                  synthesizer=IdentitySynthesizer(), cfg=CFG)
        assert result.document.decode == "unreadable" and result.nodes == []

    def test_a_readable_but_empty_document_DOES_own_its_prefix(self):
        """Decoded and genuinely claimless: the nodes an earlier version produced really are
        stale. This is the trajectory path's zero-claim unit, and the distinction from the case
        above is the whole reason `decode` is on the response."""
        result = process_document(experience(), synthesizer=_Empty("noise"), cfg=CFG)
        assert result.nodes == [] and result.owned_unit_prefixes
        assert result.stale_node_ids(["claude-code:sess-1:doc:notes_library.md-0#0"]) == []
        assert result.document.claims == "noise" and result.document.unexplained_chunks == 0


class TestClaimsVerdict:
    """A readable document with zero nodes says WHY, and a model miss is not
    mistaken for an empty document."""

    def test_a_document_with_nodes_is_kept(self):
        result = process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG)
        assert result.nodes and result.document.claims == "kept"
        assert result.document.as_dict()["claims"] == "kept"

    @pytest.mark.parametrize("empty", ["unexplained", None])
    def test_an_unexplained_empty_document_owns_nothing(self, empty):
        """No evidence the document is empty, so a previous revision's nodes stay. A backend
        that cannot say why (None) is treated the same way."""
        result = process_document(experience(), synthesizer=_Empty(empty), cfg=CFG)
        assert result.nodes == [] and result.owned_unit_prefixes == []
        assert result.document.claims == "unexplained"
        assert result.document.unexplained_chunks == result.units >= 1
        assert any(w.message.startswith("unexplained-empty:") for w in result.warnings)

    def test_a_partly_empty_document_is_kept_and_counts_the_lost_chunk(self):
        synth = _EmptyAt(index=1)
        result = process_document(experience(), synthesizer=synth, cfg=CFG,
                                  options=DocumentOptions(chunk_chars=120, concurrency=1))
        assert result.units >= 2 and result.nodes
        assert result.document.claims == "kept" and result.document.unexplained_chunks == 1
        assert result.owned_unit_prefixes

    def test_claims_that_all_fail_validation_are_rejected_not_empty(self):
        class _Blank:
            backend, granularity = "fake", "chunk"

            def synthesize(self, unit, context=()):
                return SynthesisResult(claims=[SynthesizedClaim(text=" ", cls="semantic",
                                                                source_seqs=list(unit.seqs))])

        result = process_document(experience(), synthesizer=_Blank(), cfg=CFG)
        assert result.nodes == [] and result.rejected
        assert result.document.claims == "rejected" and result.document.unexplained_chunks == 0

    def test_nothing_synthesized_has_no_verdict(self):
        result = process_document(experience({"kind": "agent-memory"}),
                                  synthesizer=IdentitySynthesizer(), cfg=CFG)
        assert result.document.claims is None


class TestCaching:
    def test_an_unexplained_empty_chunk_is_not_cached(self, tmp_path):
        """A cached model miss would be replayed on every re-drive."""
        store = LocalArtifactStore(tmp_path)
        synth = _Empty("unexplained")
        process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store)
        first = synth.calls
        again = process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store)
        assert synth.calls == 2 * first and again.from_cache is False

    def test_an_all_noise_document_is_cached(self, tmp_path):
        store = LocalArtifactStore(tmp_path)
        synth = _Empty("noise")
        process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store)
        calls = synth.calls
        again = process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store)
        assert synth.calls == calls and again.from_cache is True
        assert again.document.claims == "noise" and again.owned_unit_prefixes

    def test_an_empty_chunk_payload_without_the_noise_verdict_is_a_miss(self):
        """Artifacts written without verdicts carry no verdict; an empty one may be a miss."""
        from cognition.ng_wpc_p.document.artifacts import chunk_payload, chunk_result_from_payload
        legacy = {"content_key": "k", "claims": [], "dropped_as_noise": [1]}
        assert chunk_result_from_payload(legacy, "k") is None
        noise = chunk_payload(SynthesisResult(claims=[], dropped_as_noise=[1], empty="noise"), "k")
        hit = chunk_result_from_payload(noise, "k")
        assert hit is not None and hit.claims == [] and hit.empty == "noise"

    def test_a_chunk_cached_before_eng_514_still_hits_and_builds_a_class_only_node(self):
        from cognition.ng_wpc_p.document.artifacts import chunk_payload, chunk_result_from_payload
        legacy = {"content_key": "k", "claims": [{"text": "The book has one author.",
                                                  "class": "semantic", "source_seqs": [1],
                                                  "atc_prior": "procedural"}],
                  "dropped_as_noise": []}
        hit = chunk_result_from_payload(legacy, "k")
        assert hit is not None
        assert [(c.text, c.cls, c.source_seqs) for c in hit.claims] == [
            ("The book has one author.", "semantic", [1])]
        assert "atc_prior" not in chunk_payload(hit, "k")["claims"][0]

    def test_a_document_node_carries_class_alone(self):
        node = process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG).nodes[0]
        assert node["frame"]["class"] in ("semantic", "procedural", "episodic", "prospective")
        assert "class_posterior" not in node["frame"]
        assert "atc_prior" not in node["frame"]["provenance"]

    def test_an_empty_document_payload_without_the_noise_verdict_is_a_miss(self, tmp_path):
        """A legacy empty document artifact may be a cached model miss; replaying it would
        own the prefix and retract the previous revision's nodes."""
        from cognition.ng_wpc_p.document.artifacts import (document_artifact_payload,
                                                           document_nodes_from_payload)
        legacy = {"content_key": "k", "nodes": []}
        assert document_nodes_from_payload(legacy, "k") is None
        kw = dict(prompt_version="doc-v1", model="m", chunk_chars=1)
        assert document_nodes_from_payload(document_artifact_payload([], "k", **kw), "k") == []
        assert document_nodes_from_payload(
            document_artifact_payload([{"node_id": "a"}], "k", **kw), "k") == [{"node_id": "a"}]

        # End to end: a legacy empty artifact under the pinned key re-asks the model.
        store = LocalArtifactStore(tmp_path)
        process_document(experience(), synthesizer=_Empty("noise"), cfg=CFG, artifact_store=store)
        [name] = [p for p in tmp_path.rglob("wpc-doc-claims-*.json")]
        payload = store.load_payload(str(name.relative_to(tmp_path)))
        payload.pop("claims")
        store.save_payload(str(name.relative_to(tmp_path)), payload)
        for chunk in tmp_path.rglob("wpc-doc-chunk-*.json"):   # the legacy run cached no chunks
            chunk.unlink()
        synth = _Empty("unexplained")
        again = process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store)
        assert synth.calls and again.from_cache is False and again.owned_unit_prefixes == []

    def test_the_whole_document_artifact_replays_without_calling_the_model(self, tmp_path):
        store = LocalArtifactStore(tmp_path)
        synth = _ClaimsPerChunk(1)
        first = process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store)
        calls = synth.calls
        second = process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store)
        assert synth.calls == calls and second.from_cache is True
        assert [n["node_id"] for n in second.nodes] == [n["node_id"] for n in first.nodes]

    def test_a_cache_hit_still_owns_the_prefix(self, tmp_path):
        """A hit that claimed no prefix would silently skip supersession on replay."""
        store = LocalArtifactStore(tmp_path)
        process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG, artifact_store=store)
        hit = process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG, artifact_store=store)
        assert hit.from_cache and hit.owned_unit_prefixes and hit.units >= 1

    def test_a_retry_resumes_from_the_chunk_cache(self, tmp_path):
        store = LocalArtifactStore(tmp_path)
        synth = _FailsChunk(index=2)
        with pytest.raises(RuntimeError):
            process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store,
                             options=DocumentOptions(chunk_chars=120, concurrency=1))
        # The first attempt reached chunks 1 and 2 and died on 2, so only chunk 1's result was
        # ever saved.
        assert synth.seen == [1, 2]
        result = process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store,
                                  options=DocumentOptions(chunk_chars=120, concurrency=1))
        # The retry does NOT ask for chunk 1 again: it resumes at the chunk that failed and
        # carries on. Without the per-chunk cache this list would start at 1 every time, and a
        # document near the client timeout would never finish.
        assert synth.seen[2:] == list(range(2, result.document.chunks + 1))
        assert result.nodes and result.document.decode == "ok"

    def test_the_content_key_moves_with_the_chunk_budget(self, tmp_path):
        """Chunk boundaries change both what each call sees and the chunk index in every node
        id, so a raised budget must produce new claims, not the old ones re-labelled."""
        store = LocalArtifactStore(tmp_path)
        synth = _ClaimsPerChunk(1)
        process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store,
                         options=DocumentOptions(chunk_chars=120))
        calls = synth.calls
        second = process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store,
                                  options=DocumentOptions(chunk_chars=100000))
        assert second.from_cache is False and synth.calls > calls

    def test_the_single_call_threshold_is_in_the_key_only_when_on(self):
        """It moves chunk boundaries like `chunk_chars`, so it must key the claims; off, the key is
        the one every artifact written before it existed carries."""
        from cognition.ng_wpc_p.document.artifacts import document_content_key
        kw = dict(prompt_version="doc-v2", model="m", chunk_chars=3000)
        off = document_content_key(experience(), **kw)
        assert document_content_key(experience(), **kw, single_call_chars=0) == off
        assert document_content_key(experience(), **kw, single_call_chars=6000) != off

    def test_the_content_key_moves_with_the_segmentation_version(self, tmp_path, monkeypatch):
        store = LocalArtifactStore(tmp_path)
        process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG, artifact_store=store)
        from cognition.ng_wpc_p.document.segment import DOC_SEGMENTATION_VERSION
        monkeypatch.setattr("cognition.ng_wpc_p.document.artifacts.DOC_SEGMENTATION_VERSION", DOC_SEGMENTATION_VERSION + "-next")
        assert process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG,
                                artifact_store=store).from_cache is False

    def test_f2_does_not_reuse_an_f1_artifact(self, tmp_path, monkeypatch):
        store = LocalArtifactStore(tmp_path)
        synth = _ClaimsPerChunk(1)
        monkeypatch.setattr("cognition.ng_wpc_p.document.artifacts.DOC_FORMATS_VERSION", "f1")
        process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store)
        calls = synth.calls
        monkeypatch.setattr("cognition.ng_wpc_p.document.artifacts.DOC_FORMATS_VERSION", "f2")
        fresh = process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store)
        assert not fresh.from_cache and synth.calls > calls
        assert process_document(experience(), synthesizer=synth, cfg=CFG, artifact_store=store).from_cache

    def test_no_artifact_store_still_works(self):
        assert process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG).nodes


class TestFailurePosture:
    def test_one_failed_chunk_fails_the_document(self):
        """All-or-nothing, because a document owns ONE prefix: a partial write followed by
        retraction would delete the previous version's nodes for the chunks that failed."""
        with pytest.raises(RuntimeError, match="503"):
            process_document(experience(), synthesizer=_FailsChunk(index=1), cfg=CFG,
                             options=DocumentOptions(chunk_chars=120))

    def test_node_order_does_not_depend_on_which_call_finished_first(self):
        @dataclass
        class _Jittered:
            backend, granularity = "fake", "chunk"

            def synthesize(self, unit: ClaimUnit, context=()) -> SynthesisResult:
                # Later chunks answer sooner, so completion order is the reverse of document
                # order -- if anything downstream read completion order, this would catch it.
                time.sleep(max(0.0, (6 - unit.min_seq)) * 0.002)
                return SynthesisResult(claims=[SynthesizedClaim(
                    text=unit.joined_text(), cls="semantic", source_seqs=list(unit.seqs))])

        result = process_document(experience(), synthesizer=_Jittered(), cfg=CFG,
                                  options=DocumentOptions(chunk_chars=120, concurrency=4))
        chunks = [n["metadata"]["document"]["chunk"] for n in result.nodes]
        assert chunks == sorted(chunks)

    def test_concurrency_of_one_is_the_same_answer_as_four(self):
        serial = process_document(experience(), synthesizer=_ClaimsPerChunk(1), cfg=CFG,
                                  options=DocumentOptions(chunk_chars=120, concurrency=1))
        parallel = process_document(experience(), synthesizer=_ClaimsPerChunk(1), cfg=CFG,
                                    options=DocumentOptions(chunk_chars=120, concurrency=4))
        assert [n["node_id"] for n in serial.nodes] == [n["node_id"] for n in parallel.nodes]
        assert [n["text"] for n in serial.nodes] == [n["text"] for n in parallel.nodes]


class TestWholeDocument:
    """There is no chunk cap: a document of any length is read to its end."""

    def test_every_chunk_of_a_long_document_is_synthesized(self):
        """64 chunks: twice the cap d1 shipped with, which dropped the tail with a warning."""
        text = "\n\n".join(f"Paragraph {i} records that library {i} lends books after checking a library card."
                            for i in range(64))
        synth = _ClaimsPerChunk(1)
        result = process_document(experience({"text": text}), synthesizer=synth, cfg=CFG,
                                  options=DocumentOptions(chunk_chars=100, concurrency=1))
        assert result.document.chunks == result.units == synth.calls == 64
        assert "truncated" not in result.document.as_dict()
        assert not any("truncated" in w.message for w in result.warnings)


class _CountingLimiter:

    def __init__(self):
        self.decodes = 0
        self.model_calls = 0
        self.lock = threading.Lock()

    def _counted(self, field_name):
        limiter = self

        class _Ctx:
            def __enter__(self):
                with limiter.lock:
                    setattr(limiter, field_name, getattr(limiter, field_name) + 1)

            def __exit__(self, *exc):
                return False

        return _Ctx()

    def decoding(self):
        return self._counted("decodes")

    def model_call(self):
        return self._counted("model_calls")


class _BrokenSaves(LocalArtifactStore):
    def save_payload(self, name, payload):
        raise OSError("sidecar went away")


class TestJobHooks:

    def test_progress_moves_forward_through_the_phases(self):
        seen = []
        result = process_document(experience(), synthesizer=_ClaimsPerChunk(1), cfg=CFG,
                                  options=DocumentOptions(chunk_chars=120, concurrency=3),
                                  progress=lambda phase, done, total: seen.append((phase, done, total)))
        order = ["reading", "synthesizing", "validating"]
        ranks = [(order.index(phase), done) for phase, done, _ in seen]
        assert ranks == sorted(ranks), "progress must never go backwards within a job"
        chunks = result.document.chunks
        assert ("synthesizing", chunks, chunks) in seen and seen[-1][0] == "validating"

    def test_only_model_calls_take_the_limiter_and_a_cache_hit_takes_none(self, tmp_path):
        store, limiter = LocalArtifactStore(tmp_path), _CountingLimiter()
        first = process_document(experience(), synthesizer=_ClaimsPerChunk(1), cfg=CFG,
                                 artifact_store=store, limiter=limiter,
                                 options=DocumentOptions(chunk_chars=120))
        assert limiter.decodes == 1 and limiter.model_calls == first.document.chunks
        # A new document artifact name, the same chunk texts: every chunk is a cache hit.
        limiter.model_calls = 0
        process_document(experience(sid="sess-1", received="2026-09-21T10:00:00Z"),
                         synthesizer=_ClaimsPerChunk(1), cfg=CFG, artifact_store=store,
                         limiter=limiter, options=DocumentOptions(chunk_chars=120))
        assert limiter.model_calls == 0

    def test_a_failed_cache_write_does_not_fail_the_document(self, tmp_path):
        result = process_document(experience(), synthesizer=_ClaimsPerChunk(1), cfg=CFG,
                                  artifact_store=_BrokenSaves(tmp_path),
                                  options=DocumentOptions(chunk_chars=120))
        assert result.nodes and result.document.claims == "kept"

    def test_a_document_over_the_artifact_ceiling_is_not_saved_whole(self, tmp_path, monkeypatch):
        monkeypatch.setattr("cognition.ng_wpc_p.document.core.DOCUMENT_ARTIFACT_MAX_NODES", 1)
        process_document(experience(), synthesizer=_ClaimsPerChunk(1), cfg=CFG,
                         artifact_store=LocalArtifactStore(tmp_path),
                         options=DocumentOptions(chunk_chars=120))
        assert not list(tmp_path.rglob("wpc-doc-claims-*.json"))
        assert list(tmp_path.rglob("wpc-doc-chunk-*.json")), "the chunks are still cached"


class TestOutputCeilingRecovery:
    @staticmethod
    def text():
        return ("Checkout retries failed payment webhooks three times before alerting operators. " * 8
                + "\n\n" + "Marmalade invoices retain their archive records for seven years. " * 8)

    def test_split_preserves_every_character_and_source_label(self):
        from cognition.ng_wpc_p.document.segment import subdivide_chunk
        for events in ([{'seq': 4, 'text': self.text(), 'page': 2}],
                       [{'seq': 4, 'text': '甲' * 600, 'page': 2}],
                       [{'seq': 4, 'text': 'x' * 600}, {'seq': 7, 'text': 'y' * 700}]):
            unit = ClaimUnit(kind='document', events=events)
            children = subdivide_chunk(unit)
            assert children is not None
            assert ''.join(e['text'] for child in children for e in child.events) == ''.join(e['text'] for e in events)
            assert set(s for child in children for s in child.seqs) == set(unit.seqs)
            assert all(child.events for child in children)
        assert subdivide_chunk(ClaimUnit(kind='document', events=[{'seq': 1, 'text': 'tiny'}])) is None

    def test_recovered_claims_use_only_their_child_evidence_and_replay_safely(self, tmp_path):
        from cognition.ng_wpc_p.synthesizer import SynthesisError
        calls = []
        class Backend:
            backend, granularity = 'fake', 'chunk'
            def synthesize(self, unit, context=()):
                calls.append(unit.joined_text())
                if len(unit.events) > 1:
                    raise SynthesisError('output_token_ceiling', 'bounded fake output')
                text = unit.joined_text()
                claims = [SynthesizedClaim(text=text.split('. ')[0] + '.', cls='semantic', source_seqs=unit.seqs)]
                if 'Checkout' in text:
                    claims.append(SynthesizedClaim(text='Marmalade invoices retain archive records.',
                                                   cls='semantic', source_seqs=unit.seqs))
                return SynthesisResult(claims=claims)
        cfg = WpcConfig(prompt_version='doc-v1', model='fake', grounding='enforce')
        cache = LocalArtifactStore(tmp_path)
        raw = experience({'path': 'recovery.md', 'text': self.text()})
        first = process_document(raw, synthesizer=Backend(), cfg=cfg, artifact_store=cache)
        assert len(calls) == 3
        assert len(first.nodes) == 2 and len(first.ungrounded) == 1
        assert first.nodes[0]['node_id'].endswith('0#0')
        assert first.nodes[1]['node_id'].endswith('0#2')
        assert first.owned_unit_prefixes == ['claude-code:sess-1:doc:recovery.md:']
        assert first.document.chunks == 1 and not first.document.unexplained_chunks
        # Force chunk replay rather than the whole-document node artifact.
        raw['receivedAt'] = '2026-09-22T10:00:00Z'
        second = process_document(raw, synthesizer=Backend(), cfg=cfg, artifact_store=cache)
        assert len(calls) == 3  # the split marker skips the parent; each child is cached
        assert [{k: v for k, v in node.items() if k != 'timestamp'} for node in second.nodes] == [
            {k: v for k, v in node.items() if k != 'timestamp'} for node in first.nodes]
        assert len(second.ungrounded) == 1
        assert len(self.split_markers(tmp_path)) == 1

    @staticmethod
    def split_markers(root):
        return [p for p in root.rglob('wpc-doc-chunk-*.json') if json.loads(p.read_text()).get('split')]

    def test_a_retry_after_a_failed_child_pays_only_for_that_child(self, tmp_path):
        from cognition.ng_wpc_p.synthesizer import SynthesisError
        calls, outage = [], ['Marmalade']
        class Backend:
            backend, granularity = 'fake', 'chunk'
            def synthesize(self, unit, context=()):
                text = unit.joined_text()
                calls.append(text)
                if len(unit.events) > 1:
                    raise SynthesisError('output_token_ceiling', 'bounded fake output')
                if any(word in text for word in outage):
                    raise SynthesisError('transport', 'fake provider outage')
                return SynthesisResult(claims=[SynthesizedClaim(
                    text=text.split('. ')[0] + '.', cls='semantic', source_seqs=unit.seqs)])
        cfg = WpcConfig(prompt_version='doc-v1', model='fake', grounding='enforce')
        cache = LocalArtifactStore(tmp_path)
        raw = experience({'path': 'recovery.md', 'text': self.text()})
        with pytest.raises(RuntimeError):
            process_document(raw, synthesizer=Backend(), cfg=cfg, artifact_store=cache)
        assert len(calls) == 3  # the parent, then both children; the second one failed
        outage.clear()
        calls.clear()
        result = process_document(raw, synthesizer=Backend(), cfg=cfg, artifact_store=cache)
        assert len(calls) == 1 and 'Marmalade' in calls[0]
        assert len(result.nodes) == 2

    @pytest.mark.parametrize('code', ['transport', 'no_json_object'])
    def test_non_budget_failures_are_never_split(self, code, tmp_path):
        from cognition.ng_wpc_p.synthesizer import SynthesisError
        calls = []
        class Backend:
            def synthesize(self, unit, context=()):
                calls.append(unit)
                raise SynthesisError(code, 'fake failure')
        with pytest.raises(RuntimeError):
            process_document(experience({'text': self.text()}), synthesizer=Backend(), cfg=CFG,
                             artifact_store=LocalArtifactStore(tmp_path))
        assert len(calls) == 1
        assert not self.split_markers(tmp_path)

    def test_a_recovery_runs_inside_the_doors_splitting_hook(self):
        from contextlib import contextmanager, nullcontext
        from cognition.ng_wpc_p.synthesizer import SynthesisError
        entered = []
        class Hooks:
            def decoding(self):
                return nullcontext()
            def model_call(self):
                return nullcontext()
            @contextmanager
            def splitting(self):
                entered.append('split')
                yield
        class Backend:
            def synthesize(self, unit, context=()):
                if len(unit.events) > 1:
                    raise SynthesisError('output_token_ceiling', 'fake output')
                return SynthesisResult(empty='noise', dropped_as_noise=unit.seqs)
        process_document(experience({'text': self.text()}), synthesizer=Backend(), cfg=CFG,
                         limiter=Hooks())
        assert entered == ['split']

    def test_child_failure_preserves_document_atomicity(self):
        from cognition.ng_wpc_p.synthesizer import SynthesisError
        emitted = []
        class Backend:
            def synthesize(self, unit, context=()):
                if len(unit.events) > 1:
                    raise SynthesisError('output_token_ceiling', 'fake output')
                if 'Marmalade' in unit.joined_text():
                    raise SynthesisError('no_json_object', 'failed second child')
                return SynthesisResult(claims=[SynthesizedClaim(text=unit.joined_text(), cls='semantic', source_seqs=unit.seqs)])
        with pytest.raises(RuntimeError):
            process_document(experience({'text': self.text()}), synthesizer=Backend(), cfg=CFG,
                             on_batch=lambda index, nodes: emitted.extend(nodes))
        assert emitted == []

    def test_recovery_depth_is_bounded(self):
        from cognition.ng_wpc_p.synthesizer import SynthesisError
        calls = []
        class Backend:
            def synthesize(self, unit, context=()):
                calls.append(unit)
                # Reach all four leaves; the last one still fails.
                if len(unit.joined_text()) > 2000 or 'Lastleaf' in unit.joined_text():
                    raise SynthesisError('output_token_ceiling', 'fake output')
                return SynthesisResult(empty='noise', dropped_as_noise=unit.seqs)
        text = 'Alpha ' * 1000 + 'Lastleaf ' * 150
        with pytest.raises(RuntimeError):
            process_document(experience({'text': text}), synthesizer=Backend(), cfg=CFG,
                             options=DocumentOptions(chunk_chars=10000))
        assert len(calls) == 7

    def test_unexplained_child_remains_visible_beside_kept_claims(self):
        from cognition.ng_wpc_p.synthesizer import SynthesisError
        class Backend:
            def synthesize(self, unit, context=()):
                if len(unit.events) > 1:
                    raise SynthesisError('output_token_ceiling', 'fake output')
                if 'Marmalade' in unit.joined_text():
                    return SynthesisResult(empty='unexplained')
                return SynthesisResult(claims=[SynthesizedClaim(text=unit.joined_text(), cls='semantic', source_seqs=unit.seqs)])
        result = process_document(experience({'text': self.text()}), synthesizer=Backend(), cfg=CFG)
        assert result.nodes and result.document.claims == 'kept'
        assert result.document.unexplained_chunks == 1
        assert any('unexplained-empty: 1 of 1 chunks' in warning.message for warning in result.warnings)
