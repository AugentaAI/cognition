"""Check document identity, revision order and ownership of nodes across multiple parts."""
import pytest

from cognition.ng_wpc_p import IdentitySynthesizer
from cognition.ng_wpc_p.artifacts import LocalArtifactStore
from cognition.ng_wpc_p.document import (DECODE_DELETED, document_identity, document_key,
                                         process_document, read_document_payload,
                                         render_document_text)
from cognition.ng_wpc_p.document.decode import decode_document

from test_document_core import CFG, TEXT, _ClaimsPerChunk, experience

DOC_ID = "ab" * 32
MEMORY_SID = f"memory-{DOC_ID}"
SPACE = f"claude-code:{MEMORY_SID}:doc:"
PART = f"{SPACE}{DOC_ID}:p"


def memory(text=TEXT, *, revision="r1", captured="2026-09-21T10:00:00.000Z", part=0, parts=1,
           deleted=False, sid=MEMORY_SID, **extra):
    data = {"kind": "agent-memory", "documentId": DOC_ID, "sourcePath": "notes.md",
            "title": "notes", "format": "text/markdown", "text": text,
            "sourceUpdatedAt": "2026-09-01T00:00:00.000Z", "capturedAt": captured,
            "revision": revision, "deleted": deleted, "chunkIndex": part, "chunkCount": parts,
            **extra}
    return experience(data, sid=sid)


class TestKeyAndPayload:
    def test_document_id_is_the_key_and_wins_over_path_and_id(self):
        assert document_key({"documentId": DOC_ID, "text": "x"}) == DOC_ID
        assert document_key({"documentId": DOC_ID, "path": "a.md", "id": 7}) == DOC_ID
        assert document_key({"path": "a.md", "id": 7}) == "a.md"

    def test_source_path_names_the_document_but_never_picks_its_decoder(self):
        payload = read_document_payload({"sourcePath": "notes/deploy.mdc", "text": "Some text."})
        assert payload.display_name == "notes/deploy.mdc"
        assert payload.path is None and payload.filename is None
        # `.mdc` is no extension the decoders know; as a PATH it would be unsupported_format.
        assert decode_document(payload).ok

    def test_an_absolute_source_path_is_reduced_to_its_basename(self):
        payload = read_document_payload({"sourcePath": "/Users/someone/notes/a.md", "text": "x"})
        assert payload.display_name == "a.md"

    def test_format_is_a_media_type_only_when_it_looks_like_one(self):
        assert read_document_payload({"format": "text/markdown", "text": "x"}).media_type \
            == "text/markdown"
        assert read_document_payload({"format": "markdown", "text": "x"}).media_type is None
        assert read_document_payload({"mediaType": "application/pdf", "format": "text/plain",
                                      "text": "x"}).media_type == "application/pdf"


class TestIdentity:
    def test_it_reads_every_coordinate(self):
        ident = document_identity(memory(part=1, parts=3))
        assert (ident.key, ident.part, ident.parts, ident.revision) == (DOC_ID, 1, 3, "r1")
        assert ident.order == "2026-09-21T10:00:00.000Z" and ident.deleted is False
        assert ident.split and ident.owned_prefix == SPACE
        assert ident.node_prefix == f"{PART}1:"
        assert ident.sibling_prefixes == [f"{PART}0:", f"{PART}2:"]
        assert ident.experience_id == f"{MEMORY_SID}:doc:{DOC_ID}:p1@r1"

    def test_order_falls_back_to_arrival_never_to_the_source_update_time(self):
        exp = memory(captured=None)
        assert document_identity(exp).order == exp["receivedAt"]
        assert document_identity(memory(captured="yesterday")).order == exp["receivedAt"]
        # A naive time cannot be ordered against an aware one.
        assert document_identity(memory(captured="2026-09-21T10:00:00")).order \
            == exp["receivedAt"]

    @pytest.mark.parametrize("captured", ["0001-01-01T00:00:00+01:00",
                                          "9999-12-31T23:59:59-01:00"])
    def test_a_time_with_no_utc_instant_falls_back_to_arrival(self, captured):
        exp = memory(captured=captured)
        assert document_identity(exp).order == exp["receivedAt"]

    def test_only_a_true_deleted_is_a_tombstone(self):
        assert document_identity(memory(deleted=True)).deleted
        assert not document_identity(memory(deleted="true")).deleted

    def test_a_part_past_its_count_widens_the_count(self):
        """So part 3 of a record claiming 2 parts cannot treat part 1 as a sibling-less
        write -- it keeps it."""
        ident = document_identity(memory(part=3, parts=2))
        assert ident.parts == 4 and f"{PART}1:" in ident.sibling_prefixes

    def test_a_shared_session_owns_only_the_documents_own_key(self):
        ident = document_identity(memory(sid="sess-1"))
        assert ident.owned_prefix == f"claude-code:sess-1:doc:{DOC_ID}:"
        assert ident.node_prefix == f"claude-code:sess-1:doc:{DOC_ID}:p0:"

    def test_a_document_without_an_id_keeps_the_eng_445_scheme(self):
        ident = document_identity(experience())
        assert not ident.split and ident.sibling_prefixes == []
        assert ident.owned_prefix == ident.node_prefix == "claude-code:sess-1:doc:notes_library.md-" \
            + ident.key.rsplit("-", 1)[-1] + ":"
        assert ident.revision is None and len(ident.head_revision) == 64


class TestProcessDocument:
    def test_nodes_are_named_under_their_part(self):
        result = process_document(memory(part=1, parts=2), synthesizer=IdentitySynthesizer(),
                                  cfg=CFG)
        assert result.nodes
        assert all(n["node_id"].startswith(f"{PART}1:") for n in result.nodes)
        assert result.owned_unit_prefixes == [SPACE]
        assert all(n["metadata"]["document"]["part"] == 1 for n in result.nodes)
        assert result.document.part == 1 and result.document.parts == 2

    def test_a_path_keyed_document_keeps_its_node_ids(self):
        """No `documentId`, no part segment: The original nodes are exactly what they were."""
        result = process_document(experience(), synthesizer=IdentitySynthesizer(), cfg=CFG)
        prefix = result.owned_unit_prefixes[0]
        assert all(n["node_id"].startswith(prefix) and ":p0:" not in n["node_id"]
                   for n in result.nodes)
        assert result.nodes[0]["node_id"] == f"{prefix}0#0"

    def test_stale_spares_live_siblings_and_takes_the_rest(self):
        result = process_document(memory(part=0, parts=2), synthesizer=IdentitySynthesizer(),
                                  cfg=CFG)
        emitted = [n["node_id"] for n in result.nodes]
        legacy = f"{SPACE}0123456789abcdef:0#0"
        stored = emitted + [f"{PART}0:9#0", f"{PART}1:0#0", f"{PART}2:0#0", legacy]
        assert result.stale_node_ids(stored) == sorted([f"{PART}0:9#0", f"{PART}2:0#0", legacy])

    def test_a_cache_hit_still_spares_the_siblings(self, tmp_path):
        """The whole-document artifact returns early; the sibling rule must ride on it too, or
        replaying one part from cache would retract the others."""
        store = LocalArtifactStore(tmp_path)
        exp = memory(part=0, parts=2)
        process_document(exp, synthesizer=IdentitySynthesizer(), cfg=CFG, artifact_store=store)
        hit = process_document(exp, synthesizer=IdentitySynthesizer(), cfg=CFG,
                               artifact_store=store)
        assert hit.from_cache
        assert hit.stale_node_ids([f"{PART}1:0#0"]) == []

    def test_a_tombstone_owns_the_space_and_calls_no_model(self):
        synth = _ClaimsPerChunk(2)
        result = process_document(memory("", deleted=True, revision="tomb"), synthesizer=synth,
                                  cfg=CFG)
        assert synth.calls == 0 and result.nodes == []
        assert result.owned_unit_prefixes == [SPACE]
        assert result.document.decode == DECODE_DELETED and result.document.deleted
        assert result.stale_node_ids([f"{PART}0:0#0", f"{PART}3:1#0"]) == [
            f"{PART}0:0#0", f"{PART}3:1#0"]

    def test_a_tombstone_spares_no_part_whatever_count_it_carries(self):
        """A tombstone deletes the WHOLE document: one echoing the live file's `chunkCount`
        must not keep `p1…` as live siblings, or those parts would outlive the deletion."""
        result = process_document(memory("", deleted=True, revision="tomb", parts=3),
                                  synthesizer=IdentitySynthesizer(), cfg=CFG)
        assert result.keep_prefixes == []
        stored = [f"{PART}0:0#0", f"{PART}1:0#0", f"{PART}2:0#0"]
        assert result.stale_node_ids(stored) == stored

    def test_an_emptied_memory_file_owns_the_space(self):
        result = process_document(memory("   "), synthesizer=IdentitySynthesizer(), cfg=CFG)
        assert result.document.decode == "no_text"
        assert result.owned_unit_prefixes == [SPACE] and result.nodes == []

    def test_an_empty_document_without_an_id_still_owns_nothing(self):
        """The original rule is unchanged where there is no producer identity to say the empty
        text is a revision rather than a bad payload."""
        result = process_document(experience({"path": "a.md", "text": "  "}),
                                  synthesizer=IdentitySynthesizer(), cfg=CFG)
        assert result.document.decode == "no_text" and result.owned_unit_prefixes == []

    def test_the_model_sees_the_source_path_not_a_hash(self):
        seen = []

        class _Recording:
            backend = "fake"

            def synthesize(self, unit, context=()):
                seen.append(render_document_text(unit))
                return IdentitySynthesizer().synthesize(unit, context)

        process_document(memory(), synthesizer=_Recording(), cfg=CFG)
        assert seen and all(text.startswith("[document] notes.md\n") for text in seen)

    @pytest.mark.parametrize("field", ["revision", "captured_at", "deleted", "part", "parts",
                                       "applied"])
    def test_the_report_carries_the_new_coordinates(self, field):
        report = process_document(memory(), synthesizer=IdentitySynthesizer(),
                                  cfg=CFG).document.as_dict()
        assert field in report
