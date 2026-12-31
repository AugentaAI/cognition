import hashlib

import pytest

from cognition.ng_wpc_p import IdentitySynthesizer, WpcConfig
from cognition.ng_wpc_p.document import (DocumentSourceUnavailable, LocalDocumentBlobs,
                                         ObjectDocumentBlobs, document_object_key,
                                         process_document, read_reference)
from cognition.ng_wpc_p.keys import workspace_prefix

GOLDEN = [
    ("org_1", "ws-a", "org/org_1/workspaces/ws-a/"),
    ("org_1", "ws-a2", "org/org_1/workspaces/ws-a2/"),
    ("a/b", "..", "org/a~2f~b/workspaces/~2e~~2e~/"),
    ("~", "a b", "org/~7e~/workspaces/a~20~b/"),
]
CFG = WpcConfig(prompt_version="doc-v1", model="identity-stub", processor_name="doc-wpc-p")
TEXT = ("The upload route stores an original file and lands a small reference to it.\n\n"
        "The reader derives the object key from the routing, never from the data.")
BODY = TEXT.encode("utf-8")
SHA = hashlib.sha256(BODY).hexdigest()


def experience(data, *, org="org_1", workspace="ws_1"):
    routing = {"connectorId": "conn-1", "revision": 1, "orgId": org, "workspaceId": workspace,
               "kind": "service", "direction": "inbound", "name": "File uploads",
               "caller": {"type": "user", "userId": "user_9", "orgId": "org_w"}}
    return {"v": 2, "receivedAt": "2026-10-03T10:00:00.000Z", "connectorId": "conn-1",
            "connectorRevision": 1, "org": org, "workspace": workspace, "routing": routing,
            "src": "service", "sid": "upload-notes", "proj": "", "type": "doc", "data": data}


def reference(sha=SHA, size=len(BODY), **extra):
    return {"kind": "upload", "documentId": "upload:user_9:notes.md", "filename": "notes.md",
            "mediaType": "text/markdown", "revision": sha, "capturedAt": "2026-10-03T10:00:00.000Z",
            "object": {"sha256": sha, "size": size}, **extra}


def stored(tmp_path, body=BODY, org="org_1", workspace="ws_1", sha=SHA):
    path = tmp_path / document_object_key(org, workspace, sha)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return LocalDocumentBlobs(tmp_path)


# ------------------------------------------------------------------------------------- the key

@pytest.mark.parametrize("org,workspace,prefix", GOLDEN)
def test_document_key_uses_the_workspace_prefix(org, workspace, prefix):
    assert workspace_prefix(org, workspace) == prefix
    assert document_object_key(org, workspace, SHA) == prefix + SHA


def test_one_workspaces_prefix_does_not_cover_its_extension():
    prefix = workspace_prefix("org_1", "ws-a")
    sibling = document_object_key("org_1", "ws-a2", SHA)
    assert not sibling.startswith(prefix)
    assert sibling.startswith(prefix.rstrip("/"))


@pytest.mark.parametrize("org,workspace,sha", [
    ("", "ws", "a" * 64), ("org", "", "a" * 64), ("org", "ws", "A" * 64),
    ("org", "ws", "a" * 63), ("org", "ws", "a" * 64 + "/.."), ("org", "ws", None)])
def test_the_key_refuses_what_it_cannot_name(org, workspace, sha):
    with pytest.raises(ValueError):
        document_object_key(org, workspace, sha)


# ------------------------------------------------------------------------------ verification

def test_a_reference_reads_the_verified_bytes(tmp_path):
    exp = experience(reference())
    assert read_reference(exp, exp["data"]["object"], stored(tmp_path)) == BODY


def test_the_key_comes_from_routing_so_another_workspace_cannot_be_read(tmp_path):
    # The bytes exist -- in ANOTHER Workspace. A reference landed in ws_1 must not reach them,
    # whatever its data says, because its key is built from its own routing.
    blobs = stored(tmp_path, workspace="ws_other")
    exp = experience(reference(path="org/org_1/workspaces/ws_other/" + SHA, key="ws_other"))
    with pytest.raises(ValueError, match="not in the documents store"):
        read_reference(exp, exp["data"]["object"], blobs)


@pytest.mark.parametrize("ref,match", [
    ("not-an-object", "must be an object"),
    ({"sha256": SHA}, "size must be"),
    ({"sha256": SHA, "size": True}, "size must be"),
    ({"sha256": SHA, "size": -1}, "size must be"),
    ({"sha256": "nope", "size": 1}, "sha256 must be"),
])
def test_a_malformed_reference_is_a_value_error(tmp_path, ref, match):
    with pytest.raises(ValueError, match=match):
        read_reference(experience({"object": ref}), ref, stored(tmp_path))


def test_missing_routing_is_refused_rather_than_defaulted(tmp_path):
    exp = experience(reference())
    exp["routing"].pop("workspaceId")
    with pytest.raises(ValueError, match="routing's organization and Workspace"):
        read_reference(exp, exp["data"]["object"], stored(tmp_path))


def test_size_and_hash_are_both_checked(tmp_path):
    exp = experience(reference(size=len(BODY) + 1))
    with pytest.raises(ValueError, match="not the"):
        read_reference(exp, exp["data"]["object"], stored(tmp_path))
    tampered = b"X" + BODY[1:]
    exp = experience(reference())
    with pytest.raises(ValueError, match="sha256 does not match"):
        read_reference(exp, exp["data"]["object"], stored(tmp_path, body=tampered))


def test_no_store_and_an_unreachable_store_are_unavailable_not_unreadable():
    exp = experience(reference())
    with pytest.raises(DocumentSourceUnavailable):
        read_reference(exp, exp["data"]["object"], None)

    class Down:
        def get_bytes(self, key):
            raise ConnectionError("sidecar gone")

    with pytest.raises(DocumentSourceUnavailable, match="sidecar gone"):
        read_reference(exp, exp["data"]["object"], ObjectDocumentBlobs(Down()))
    assert not issubclass(DocumentSourceUnavailable, ValueError)


def test_the_object_adapter_passes_absence_through():
    class Empty:
        def get_bytes(self, key):
            return None

    assert ObjectDocumentBlobs(Empty()).read("org/o/workspaces/w/" + SHA) is None


# ---------------------------------------------------------------------------------- pipeline

def test_a_reference_decodes_exactly_like_the_same_file_inline(tmp_path):
    by_reference = process_document(experience(reference()), synthesizer=IdentitySynthesizer(),
                                     cfg=CFG, document_blobs=stored(tmp_path))
    inline = reference()
    del inline["object"]
    inline["text"] = TEXT
    by_value = process_document(experience(inline), synthesizer=IdentitySynthesizer(), cfg=CFG)
    assert by_reference.document.decode == "ok"
    assert [n["text"] for n in by_reference.nodes] == [n["text"] for n in by_value.nodes]
    assert [n["node_id"] for n in by_reference.nodes] == [n["node_id"] for n in by_value.nodes]
    assert by_reference.document.revision == SHA


def test_a_wrong_reference_is_unreadable_and_owns_nothing(tmp_path):
    result = process_document(experience(reference(size=3)), synthesizer=IdentitySynthesizer(),
                              cfg=CFG, document_blobs=stored(tmp_path))
    assert result.document.decode == "unreadable"
    assert result.owned_unit_prefixes == [] and result.nodes == []


def test_an_unavailable_store_propagates_out_of_the_pipeline():
    with pytest.raises(DocumentSourceUnavailable):
        process_document(experience(reference()), synthesizer=IdentitySynthesizer(), cfg=CFG,
                         document_blobs=None)


def test_a_tombstone_needs_no_bytes():
    result = process_document(experience({**reference(), "deleted": True}),
                              synthesizer=IdentitySynthesizer(), cfg=CFG, document_blobs=None)
    assert result.document.decode == "deleted"
