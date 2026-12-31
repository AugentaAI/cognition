import json
import time
from dataclasses import dataclass, field
from typing import List, Optional

import pytest

from cognition.ng_wpc_p.artifacts import (DEFAULT_ARTIFACT_CONTAINER, ObjectArtifactStore,
                                          LocalArtifactStore, artifact_name, artifact_payload,
                                          check_erase_prefix, content_key, experience_seq_range,
                                          nodes_from_payload, resolve_artifact_container)
from cognition.ng_wpc_p.keys import workspace_prefix

ORG, WS = "org-1", "ws-a"
PREFIX = "org/org-1/workspaces/ws-a/"


def routed(experience: dict, org: str = ORG, workspace: str = WS) -> dict:
    """`experience` as landing leaves it: flat attribution and the routing snapshot agreeing."""
    return {**experience, "org": org, "workspace": workspace,
            "routing": {"connectorId": "conn-1", "revision": 1, "orgId": org,
                        "workspaceId": workspace}}


EXPERIENCE = {
    "v": 1, "receivedAt": "2026-07-16T09:00:10.000Z", "sid": "sess-1", "src": "claude-code",
    "org": ORG, "workspace": WS,
    "routing": {"connectorId": "conn-1", "revision": 1, "orgId": ORG, "workspaceId": WS},
    "events": [
        {"seq": 10, "ts": "2026-07-16T09:00:00Z", "kind": "msg", "role": "user", "text": "hi"},
        {"seq": 12, "ts": "2026-07-16T09:00:02Z", "kind": "msg", "role": "assistant", "text": "hey"},
    ],
}
NODES = [{"node_id": "claude-code:sess-1:10-12#0", "text": "a claim", "timestamp": "t",
         "members": [], "frame": {}, "metadata": {}}]


def _experience(sid: str = "sess-1") -> dict:
    """A copy of EXPERIENCE with a distinct sid — for the collision/identity tests below, which
    need two experiences that are genuinely different bytes."""
    return {**EXPERIENCE, "sid": sid}


def test_experience_seq_range_over_events():
    assert experience_seq_range(EXPERIENCE) == (10, 12)


def test_experience_seq_range_defaults_to_zero_zero_when_no_seqs():
    assert experience_seq_range({"events": [{"text": "no seq here"}]}) == (0, 0)
    assert experience_seq_range({}) == (0, 0)


def test_experience_seq_range_accepts_float_seqs():
    """The artifact filename's seq range must use the SAME seq predicate as unit segmentation:
    an int-only filter put a float-seq producer's artifact at `0-0` while the node ids inside it
    said `10-12`, so the artifact no longer lined up with the experience it came from."""
    floats = {**EXPERIENCE, "events": [{**e, "seq": float(e["seq"])} for e in EXPERIENCE["events"]]}
    assert experience_seq_range(floats) == (10, 12)


def test_experience_seq_range_ignores_bool_and_non_finite_seqs():
    assert experience_seq_range({"events": [{"seq": True}, {"seq": float("nan")}]}) == (0, 0)


def test_content_key_is_deterministic_given_the_same_inputs():
    a = content_key(EXPERIENCE, prompt_version="v1", model="stub")
    b = content_key(EXPERIENCE, prompt_version="v1", model="stub")
    assert a == b


def test_segmentation_version_invalidates_cached_claims(monkeypatch):
    from cognition.ng_wpc_p import segment
    old = content_key(EXPERIENCE, prompt_version="v2", model="stub")
    monkeypatch.setattr(segment, "SEGMENTATION_VERSION", "next")
    assert content_key(EXPERIENCE, prompt_version="v2", model="stub") != old
    assert artifact_payload(EXPERIENCE, [], prompt_version="v2", model="stub")["segmentation_version"] == "next"


def test_content_key_is_independent_of_dict_key_order():
    reordered = json.loads(json.dumps(EXPERIENCE))   # same content, dict built fresh
    shuffled = {k: reordered[k] for k in reversed(list(reordered))}
    a = content_key(EXPERIENCE, prompt_version="v1", model="stub")
    b = content_key(shuffled, prompt_version="v1", model="stub")
    assert a == b


def test_content_key_differs_across_prompt_version():
    a = content_key(EXPERIENCE, prompt_version="v1", model="stub")
    b = content_key(EXPERIENCE, prompt_version="v2", model="stub")
    assert a != b


def test_content_key_differs_across_model():
    a = content_key(EXPERIENCE, prompt_version="v1", model="stub")
    b = content_key(EXPERIENCE, prompt_version="v1", model="a model")
    assert a != b


def test_content_key_differs_across_experience_bytes():
    other = dict(EXPERIENCE, sid="sess-2")
    a = content_key(EXPERIENCE, prompt_version="v1", model="stub")
    b = content_key(other, prompt_version="v1", model="stub")
    assert a != b


def test_path_for_encodes_the_full_key_the_artifact_is_keyed_by(tmp_path):
    """The filename must carry seq range, prompt_version, AND the content key -- otherwise a
    new prompt/model overwrites the artifact an existing digest was computed from."""
    store = LocalArtifactStore(root=tmp_path)
    key = content_key(EXPERIENCE, prompt_version="v1", model="stub")
    path = store.path_for(EXPERIENCE, prompt_version="v1", model="stub")
    assert path == tmp_path / PREFIX / "sess-1" / f"wpc-claims-10-12-v1-{key[:16]}.json"


def test_path_for_never_collides_across_prompt_version_or_model(tmp_path):
    store = LocalArtifactStore(root=tmp_path)
    paths = {
        store.path_for(EXPERIENCE, prompt_version="v1", model="stub"),
        store.path_for(EXPERIENCE, prompt_version="v2", model="stub"),
        store.path_for(EXPERIENCE, prompt_version="v1", model="a model"),
    }
    assert len(paths) == 3


def test_reprocessing_under_a_new_prompt_version_retains_the_old_artifact(tmp_path):
    """The auditability guarantee: as-of-t replay of a digest computed from v1's claims must
    keep working after a v2 reprocess, so v2 must NOT clobber v1's file."""
    store = LocalArtifactStore(root=tmp_path)
    v2_nodes = [dict(NODES[0], text="a better claim")]

    store.save(EXPERIENCE, NODES, prompt_version="v1", model="stub")
    store.save(EXPERIENCE, v2_nodes, prompt_version="v2", model="stub")

    assert store.load(EXPERIENCE, prompt_version="v1", model="stub") == NODES
    assert store.load(EXPERIENCE, prompt_version="v2", model="stub") == v2_nodes


def test_save_then_load_round_trips_the_node_list(tmp_path):
    store = LocalArtifactStore(root=tmp_path)
    assert store.load(EXPERIENCE, prompt_version="v1", model="stub") is None   # miss first

    store.save(EXPERIENCE, NODES, prompt_version="v1", model="stub")
    loaded = store.load(EXPERIENCE, prompt_version="v1", model="stub")
    assert loaded == NODES


def test_load_is_a_miss_on_prompt_version_mismatch(tmp_path):
    store = LocalArtifactStore(root=tmp_path)
    store.save(EXPERIENCE, NODES, prompt_version="v1", model="stub")
    assert store.load(EXPERIENCE, prompt_version="v2", model="stub") is None


def test_load_is_a_miss_on_model_mismatch_even_with_a_file_present(tmp_path):
    """A different model must never be served another model's cached claims. Two independent
    defenses: the model is folded into the content key that rides in the FILENAME, and the full
    key is re-checked inside `load` so even a truncation collision degrades to a miss."""
    store = LocalArtifactStore(root=tmp_path)
    store.save(EXPERIENCE, NODES, prompt_version="v1", model="stub")
    assert store.load(EXPERIENCE, prompt_version="v1", model="a model") is None


def test_load_is_a_miss_when_the_stored_content_key_does_not_match(tmp_path):
    """Directly exercise the in-file `content_key` re-check (the second defense), by planting a
    file at the exact path `load` will look at but with a foreign key inside it."""
    store = LocalArtifactStore(root=tmp_path)
    path = store.path_for(EXPERIENCE, prompt_version="v1", model="stub")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"content_key": "deadbeef", "prompt_version": "v1",
                                "model": "stub", "nodes": NODES}))
    assert store.load(EXPERIENCE, prompt_version="v1", model="stub") is None


def test_load_is_a_miss_on_a_corrupt_artifact_file_rather_than_raising(tmp_path):
    store = LocalArtifactStore(root=tmp_path)
    path = store.path_for(EXPERIENCE, prompt_version="v1", model="stub")
    path.parent.mkdir(parents=True)
    path.write_text("{not valid json")
    assert store.load(EXPERIENCE, prompt_version="v1", model="stub") is None


def test_different_experiences_get_independent_artifacts(tmp_path):
    store = LocalArtifactStore(root=tmp_path)
    other = dict(EXPERIENCE, sid="sess-2")
    store.save(EXPERIENCE, NODES, prompt_version="v1", model="stub")
    assert store.load(other, prompt_version="v1", model="stub") is None


# --------------------------------------------------------------- container resolution

def test_artifact_container_defaults_to_wpc_claims():
    assert resolve_artifact_container(None) == DEFAULT_ARTIFACT_CONTAINER
    assert resolve_artifact_container("  ") == DEFAULT_ARTIFACT_CONTAINER
    assert resolve_artifact_container("custom-claims") == "custom-claims"


def test_artifact_container_refuses_the_experiences_container():
    with pytest.raises(ValueError, match="EXPERIENCES container"):
        resolve_artifact_container("experiences", experiences_container="experiences")
    # a DIFFERENT container in the same account is exactly the intended shape
    assert resolve_artifact_container("wpc-claims", experiences_container="experiences") == \
        "wpc-claims"


# --------------------------------------------------------------- adapter-shared identity

def test_local_and_blob_adapters_agree_on_artifact_identity(tmp_path):
    exp = _experience()
    name = artifact_name(exp, prompt_version="v1", model="m")
    local = LocalArtifactStore(tmp_path)
    assert local.path_for(exp, prompt_version="v1", model="m") == tmp_path / name
    assert name.startswith(PREFIX + "sess-1/wpc-claims-") and name.endswith(".json")


def test_nodes_from_payload_rejects_a_truncation_collision():
    """The key-recheck that makes a 64-bit name truncation safe: the FULL key is stored inside
    the document, so a colliding name degrades to a cache miss rather than serving another
    experience's claims. Shared by every adapter on purpose -- duplicated, one would lose it."""
    exp = _experience()
    good = artifact_payload(exp, [{"node_id": "n1"}], prompt_version="v1", model="m")
    assert nodes_from_payload(good, exp, prompt_version="v1", model="m") == [{"node_id": "n1"}]
    # same name, different underlying experience => stored key mismatches => miss
    other = artifact_payload(_experience(sid="sess-2"), [{"node_id": "x"}],
                             prompt_version="v1", model="m")
    assert nodes_from_payload(other, exp, prompt_version="v1", model="m") is None
    for bad in (None, [], "nope", {}, {"content_key": "zz", "nodes": []}):
        assert nodes_from_payload(bad, exp, prompt_version="v1", model="m") is None


def test_nodes_from_payload_rejects_a_non_list_nodes_field():
    exp = _experience()
    payload = artifact_payload(exp, [], prompt_version="v1", model="m")
    payload["nodes"] = {"not": "a list"}
    assert nodes_from_payload(payload, exp, prompt_version="v1", model="m") is None


class _FakeStore:
    """The ObjectStore surface this adapter uses, and nothing else."""

    def __init__(self, *, fail_get=False):
        self.saved = {}
        self._fail_get = fail_get

    def get(self, key):
        if self._fail_get:
            raise RuntimeError("transient read failure")
        return self.saved.get(key)

    def put(self, key, body, content_type=None):  # noqa: ARG002 - mirrors the port
        self.saved[key] = body


def test_object_adapter_round_trips_an_artifact():
    store = _FakeStore()
    adapter = ObjectArtifactStore(store=store)
    exp = routed({"src": "claude-code", "sid": "s1", "proj": "/p",
                  "events": [{"seq": 1, "ts": "t"}]})
    nodes = [{"node_id": "n1", "claim": "c"}]
    adapter.save(exp, nodes, prompt_version="v1", model="m")
    assert len(store.saved) == 1
    assert adapter.load(exp, prompt_version="v1", model="m") is not None


def test_object_adapter_treats_a_miss_as_re_synthesize():
    # A miss, a transient read error and a corrupt document all mean the same thing to the
    # caller. The artifact store is a cache in front of the LLM: a broken cache must degrade to
    # a paid call, never sink the sweep.
    exp = routed({"src": "claude-code", "sid": "s1", "proj": "/p",
                  "events": [{"seq": 1, "ts": "t"}]})
    assert ObjectArtifactStore(store=_FakeStore()).load(exp, prompt_version="v1", model="m") is None
    assert ObjectArtifactStore(store=_FakeStore(fail_get=True)).load(exp, prompt_version="v1", model="m") is None


def test_object_adapter_save_is_deterministic_by_name():
    # Overwrite is safe BECAUSE the content key is in the name: the same triple can only produce
    # the same name, so a rewrite is byte-identical — which is what makes redelivery idempotent.
    store = _FakeStore()
    adapter = ObjectArtifactStore(store=store)
    exp = routed({"src": "claude-code", "sid": "s1", "proj": "/p",
                  "events": [{"seq": 1, "ts": "t"}]})
    nodes = [{"node_id": "n1", "claim": "c"}]
    adapter.save(exp, nodes, prompt_version="v1", model="m")
    first = dict(store.saved)
    adapter.save(exp, nodes, prompt_version="v1", model="m")
    assert store.saved == first


def test_turn_render_version_invalidates_only_turn_artifacts(monkeypatch):
    from cognition.ng_wpc_p import turn_render
    unit_key = content_key(EXPERIENCE, prompt_version='v3', model='stub')
    turn_key = content_key(EXPERIENCE, prompt_version='v3', model='stub', granularity='turn')
    monkeypatch.setattr(turn_render, 'TURN_RENDER_VERSION', 'next')
    assert content_key(EXPERIENCE, prompt_version='v3', model='stub') == unit_key
    assert content_key(EXPERIENCE, prompt_version='v3', model='stub', granularity='turn') != turn_key
    assert artifact_payload(EXPERIENCE, [], prompt_version='v3', model='stub',
                            granularity='turn')['turn_render_version'] == 'next'


class TestNamedPayloads:
    """`load_payload`/`save_payload`: addressing a name directly, which the document
    path's per-chunk cache needs because a chunk's identity is a rendered chunk, not an
    envelope. Same never-raise-on-load posture as `load`."""

    def test_local_round_trip(self, tmp_path):
        store = LocalArtifactStore(tmp_path)
        store.save_payload("sess-1/wpc-doc-chunk-a.json", {"content_key": "k", "claims": []})
        assert store.load_payload("sess-1/wpc-doc-chunk-a.json") == {"content_key": "k",
                                                                     "claims": []}

    def test_local_miss_is_none(self, tmp_path):
        assert LocalArtifactStore(tmp_path).load_payload("nothing/here.json") is None

    def test_local_corrupt_is_a_miss_never_a_crash(self, tmp_path):
        (tmp_path / "x.json").write_text("{not json", encoding="utf-8")
        assert LocalArtifactStore(tmp_path).load_payload("x.json") is None

    def test_object_round_trip(self):
        store = _FakeStore()
        adapter = ObjectArtifactStore(store=store)
        adapter.save_payload("sess-1/chunk.json", {"content_key": "k"})
        assert adapter.load_payload("sess-1/chunk.json") == {"content_key": "k"}
        assert store.saved["sess-1/chunk.json"]

    def test_object_read_failure_degrades_to_a_paid_call(self):
        """The artifact store is a cache in front of the LLM: a broken cache must cost money,
        never sink the caller."""
        assert ObjectArtifactStore(store=_FakeStore(fail_get=True)).load_payload("x.json") is None

    def test_a_non_object_body_is_a_miss(self):
        store = _FakeStore()
        store.saved["x.json"] = "[1, 2, 3]"
        assert ObjectArtifactStore(store=store).load_payload("x.json") is None


# --------------------------------------------------------------- the Workspace prefix

def test_every_artifact_is_named_under_its_workspace():
    """The same session ID can occur in different workspaces."""
    name = artifact_name(EXPERIENCE, prompt_version="v1", model="m")
    assert name.startswith(PREFIX + "sess-1/")
    other = artifact_name(routed(EXPERIENCE, workspace="ws-a2"), prompt_version="v1", model="m")
    assert other.startswith("org/org-1/workspaces/ws-a2/sess-1/")
    # Same sid, same events, another Workspace: a different name, and outside ws-a's prefix.
    assert not other.startswith(PREFIX)


def test_the_prefix_comes_from_routing_not_the_flat_attribution():
    flat_lies = {**EXPERIENCE, "org": "org-x", "workspace": "ws-x"}
    assert artifact_name(flat_lies, prompt_version="v1", model="m").startswith(PREFIX)


@pytest.mark.parametrize("sid", ["../x", "../../etc", "a/b", "~2f~", "."])
def test_a_hostile_sid_stays_one_segment_inside_the_prefix(tmp_path, sid):
    exp = {**EXPERIENCE, "sid": sid}
    name = artifact_name(exp, prompt_version="v1", model="m")
    rest = name[len(PREFIX):]
    assert name.startswith(PREFIX) and rest.count("/") == 1, name
    assert ".." not in rest.split("/")[0].replace("~2e~", "")
    store = LocalArtifactStore(tmp_path / "store")
    store.save(exp, NODES, prompt_version="v1", model="m")
    written = [p for p in tmp_path.rglob("*.json")]
    assert len(written) == 1
    assert str(written[0]).startswith(str(tmp_path / "store" / PREFIX))
    assert store.load(exp, prompt_version="v1", model="m") == NODES


@pytest.mark.parametrize("routing", [None, {}, {"orgId": ORG}, {"orgId": "", "workspaceId": WS},
                                     {"orgId": ORG, "workspaceId": 7}])
def test_no_coordinates_means_no_cache_never_an_unprefixed_key(tmp_path, capsys, routing):
    exp = {k: v for k, v in EXPERIENCE.items() if k != "routing"}
    if routing is not None:
        exp["routing"] = routing
    assert artifact_name(exp, prompt_version="v1", model="m") is None
    local = LocalArtifactStore(tmp_path)
    local.save(exp, NODES, prompt_version="v1", model="m")
    assert list(tmp_path.rglob("*")) == []
    assert local.load(exp, prompt_version="v1", model="m") is None
    remote = _FakeStore()
    adapter = ObjectArtifactStore(store=remote)
    adapter.save(exp, NODES, prompt_version="v1", model="m")
    assert remote.saved == {}
    assert adapter.load(exp, prompt_version="v1", model="m") is None
    assert "not cached" in capsys.readouterr().err


def test_the_cache_uses_the_workspace_prefix():
    """`keys.workspace_prefix` against `workspaceObjectPrefix` is pinned per golden case in
    `test_document_reference.py`; this is the one spelling the cache uses."""
    assert workspace_prefix(ORG, WS) == PREFIX


@pytest.mark.parametrize("prefix", ["org/org-1/workspaces/ws-a", "", "/", "org//ws/", "org/../x/",
                                    "./", None])
def test_erase_refuses_anything_but_a_slash_terminated_prefix(tmp_path, prefix):
    """The guard that keeps `ws-a` from erasing `ws-a2`: providers match prefixes as plain
    strings, so the unterminated form names both."""
    with pytest.raises(ValueError):
        check_erase_prefix(prefix)
    with pytest.raises(ValueError):
        LocalArtifactStore(tmp_path).erase_prefix(prefix, deadline=time.monotonic() + 5)
    with pytest.raises(ValueError):
        ObjectArtifactStore(store=_ListingStore()).erase_prefix(prefix,
                                                                deadline=time.monotonic() + 5)


def _two_workspaces(adapter) -> None:
    for sid in ("sess-1", "sess-2", "shared-session"):
        for workspace in ("ws-a", "ws-a2"):
            exp = routed({**EXPERIENCE, "sid": sid}, workspace=workspace)
            adapter.save(exp, NODES, prompt_version="v1", model="m")
            adapter.save_payload(workspace_prefix(ORG, workspace) + "phrases/model/abc.json",
                                 {"answers": {}})


def test_local_erase_takes_one_workspace_and_leaves_its_prefix_sibling(tmp_path):
    store = LocalArtifactStore(tmp_path)
    _two_workspaces(store)
    sibling = {p: p.read_bytes() for p in (tmp_path / "org/org-1/workspaces/ws-a2").rglob("*")
               if p.is_file()}
    assert len(sibling) == 4
    deleted, done = store.erase_prefix(PREFIX, deadline=0.0)       # one file, then out of time
    assert (deleted, done) == (1, False)
    total = deleted
    while not done:
        deleted, done = store.erase_prefix(PREFIX, deadline=time.monotonic() + 5)
        total += deleted
    assert total == 4 and not (tmp_path / PREFIX).exists()
    assert {p: p.read_bytes() for p in (tmp_path / "org/org-1/workspaces/ws-a2").rglob("*")
            if p.is_file()} == sibling
    assert store.erase_prefix(PREFIX, deadline=0.0) == (0, True)   # idempotent


@dataclass
class _Page:
    keys: List[str]
    cursor: Optional[str] = None
    truncated: bool = False


@dataclass
class _ListingStore:
    """An object store whose ENUMERATION is capped, like azblob's 5000 and s3's 1000: `list`
    sees at most `cap` keys, matches its prefix as a plain string, and pages client-side."""

    cap: int = 1000
    saved: dict = field(default_factory=dict)
    lists: int = 0

    def get(self, key):
        return self.saved.get(key)

    def put(self, key, body, content_type=None):  # noqa: ARG002 - mirrors the port
        self.saved[key] = body

    def delete(self, key):
        self.saved.pop(key, None)

    def list(self, prefix, *, limit=200, cursor=None):
        self.lists += 1
        matched = sorted(k for k in self.saved if k.startswith(prefix))
        capped = matched[:self.cap]
        start = 0 if cursor is None else next((i for i, k in enumerate(capped) if k > cursor),
                                              len(capped))
        page = capped[start:start + limit]
        more = len(capped) > start + limit
        return _Page(keys=page, cursor=page[-1] if more and page else None,
                     truncated=len(matched) > self.cap)


def test_object_erase_relists_past_a_capped_enumeration_and_spares_the_sibling():
    store = _ListingStore(cap=2)
    adapter = ObjectArtifactStore(store=store)
    _two_workspaces(adapter)
    sibling = {k: v for k, v in store.saved.items() if k.startswith("org/org-1/workspaces/ws-a2/")}
    assert len(sibling) == 4
    # A plain-string listing of the UNTERMINATED prefix would have taken ws-a2 too.
    assert sum(k.startswith("org/org-1/workspaces/ws-a") for k in store.saved) == 8
    deleted, done = adapter.erase_prefix(PREFIX, deadline=time.monotonic() + 5)
    assert (deleted, done) == (4, True)
    assert store.lists >= 3, "a capped enumeration is re-listed, never paged past"
    assert {k: v for k, v in store.saved.items()} == sibling
    assert adapter.erase_prefix(PREFIX, deadline=0.0) == (0, True)


def test_object_erase_stops_at_the_deadline_and_resumes():
    store = _ListingStore()
    adapter = ObjectArtifactStore(store=store)
    _two_workspaces(adapter)
    assert adapter.erase_prefix(PREFIX, deadline=0.0) == (1, False)
    deleted, done = adapter.erase_prefix(PREFIX, deadline=time.monotonic() + 5)
    assert (deleted, done) == (3, True)


def test_an_empty_but_truncated_listing_is_not_done():
    class _Liar(_ListingStore):
        def list(self, prefix, *, limit=200, cursor=None):
            return _Page(keys=[], truncated=True)

    assert ObjectArtifactStore(store=_Liar()).erase_prefix(PREFIX, deadline=0.0) == (0, False)


def test_a_listing_outside_the_prefix_deletes_nothing():
    class _Broken(_ListingStore):
        def list(self, prefix, *, limit=200, cursor=None):
            return _Page(keys=["org/org-1/workspaces/ws-a2/sess-1/x.json"])

    store = _Broken(saved={"org/org-1/workspaces/ws-a2/sess-1/x.json": "{}"})
    with pytest.raises(ValueError, match="outside the prefix"):
        ObjectArtifactStore(store=store).erase_prefix(PREFIX, deadline=time.monotonic() + 5)
    assert store.saved
