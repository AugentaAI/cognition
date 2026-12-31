import json
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from cognition.ng_wpc_p.artifacts import LocalArtifactStore
from cognition.ng_wpc_p.core import (WpcConfig, experience_to_wpc_expnodes, mark_as_fallback,
                                     process_experience)
from cognition.ng_wpc_p.segment import ClaimUnit
from cognition.ng_wpc_p.synthesizer import IdentitySynthesizer, SynthesisResult

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


@dataclass
class _CountingSynthesizer:
    inner: object
    calls: int = 0

    def synthesize(self, unit: ClaimUnit, context=()) -> SynthesisResult:
        self.calls += 1
        return self.inner.synthesize(unit, context)


def test_claude_experience_end_to_end_shape_and_count():
    result = process_experience(_load("experience_claude.json"), synthesizer=IdentitySynthesizer())
    assert result.rejected == []
    # user, agent prose, outcome: the tool steps (15-18) never reach extraction, so the agent's
    # prose on either side of them (13, 14 and 19) is one unit.
    assert len(result.nodes) == 3

    ids = [n["node_id"] for n in result.nodes]
    assert len(ids) == len(set(ids))
    assert ids == [
        "claude-code:sess-cc-1:12-12#0",
        "claude-code:sess-cc-1:13-19#0",
        "claude-code:sess-cc-1:20-20#0",
    ]
    for node in result.nodes:
        assert node["text"]
        assert node["timestamp"]
        assert node["frame"]["class"] in ("semantic", "procedural", "episodic", "prospective")
        # `class` is the node's only class field.
        assert "class_posterior" not in node["frame"]
        prov = node["frame"]["provenance"]
        assert "atc_prior" not in prov
        assert prov["processor"] == "at-wpc-p"
        assert prov["source_seqs"]
        assert prov["fallback"] is None


def test_codex_experience_end_to_end_shape_and_count():
    result = process_experience(_load("experience_codex.json"), synthesizer=IdentitySynthesizer())
    assert result.rejected == []
    assert len(result.nodes) == 3              # user, agent prose (2 and 5; tools dropped), outcome


def test_attribution_threaded_onto_metadata_and_members():
    result = process_experience(_load("experience_claude.json"), synthesizer=IdentitySynthesizer())
    for node in result.nodes:
        assert node["metadata"]["org"] == "org-acme"
        assert node["metadata"]["workspace"] == "ws-default"
        assert node["metadata"]["connectorId"] == "link-demo-claude"
        assert node["metadata"]["connectorRevision"] == 1
        assert node["metadata"]["connectorKind"] == "agent"
        assert node["members"] == ["user-demo"]


def test_api_key_caller_is_attributed_to_its_connector():
    result = process_experience(_load("experience_codex.json"), synthesizer=IdentitySynthesizer())
    for node in result.nodes:
        assert node["members"] == ["link-demo-codex"]


def test_experience_to_wpc_expnodes_matches_process_experience_nodes():
    experience = _load("experience_claude.json")
    via_wrapper = experience_to_wpc_expnodes(experience, synthesizer=IdentitySynthesizer())
    via_full = process_experience(experience, synthesizer=IdentitySynthesizer()).nodes
    assert via_wrapper == via_full


def test_process_experience_is_idempotent_via_the_artifact_store(tmp_path):
    experience = _load("experience_claude.json")
    store = LocalArtifactStore(root=tmp_path)
    counting = _CountingSynthesizer(inner=IdentitySynthesizer())

    first = process_experience(experience, synthesizer=counting, artifact_store=store)
    assert first.from_cache is False
    assert counting.calls == 3                 # once per claim unit

    second = process_experience(experience, synthesizer=counting, artifact_store=store)
    assert second.from_cache is True
    assert counting.calls == 3                 # UNCHANGED -- no second synthesis
    assert second.nodes == first.nodes


def test_a_new_prompt_version_bypasses_the_cache_and_resynthesizes(tmp_path):
    experience = _load("experience_claude.json")
    store = LocalArtifactStore(root=tmp_path)
    counting = _CountingSynthesizer(inner=IdentitySynthesizer())

    process_experience(experience, synthesizer=counting, artifact_store=store,
                       cfg=WpcConfig(prompt_version="v1"))
    assert counting.calls == 3

    process_experience(experience, synthesizer=counting, artifact_store=store,
                       cfg=WpcConfig(prompt_version="v2"))
    assert counting.calls == 6                 # a distinct prompt_version is a cache miss


def test_duplicate_node_id_within_one_experience_raises():
    # Two units that both reduce to seq range 5-5 (a user event and, after it, a same-seq
    # assistant event) collide on node_id -- this must fail loudly, never silently drop one.
    experience = {
        "src": "claude-code", "sid": "sess-collide", "receivedAt": "2026-01-01T00:00:00Z",
        "events": [
            {"seq": 5, "ts": "2026-01-01T00:00:00Z", "kind": "msg", "role": "user", "text": "hi"},
            {"seq": 6, "ts": "2026-01-01T00:00:01Z", "kind": "tool", "tool_name": "x",
             "text": "did a thing"},
            {"seq": 5, "ts": "2026-01-01T00:00:02Z", "kind": "msg", "role": "assistant",
             "text": "collides on purpose"},
        ],
    }
    with pytest.raises(ValueError, match="duplicate node_id"):
        process_experience(experience, synthesizer=IdentitySynthesizer())


def test_missing_ts_with_no_experience_fallback_raises():
    experience = {
        "src": "claude-code", "sid": "sess-no-ts",
        "events": [{"seq": 1, "kind": "msg", "role": "user", "text": "no timestamp anywhere"}],
    }
    with pytest.raises(ValueError, match="no event 'ts'"):
        process_experience(experience, synthesizer=IdentitySynthesizer())


def test_mark_as_fallback_stamps_provenance_without_mutating_the_input():
    atc_node = {
        "node_id": "claude-code:sess-1:10", "text": "legacy ATC node", "timestamp": "t",
        "members": [], "frame": {"class": "semantic", "provenance": "claude-code:sess-1#10"},
        "metadata": {},
    }
    marked = mark_as_fallback([atc_node])

    assert atc_node["frame"]["provenance"] == "claude-code:sess-1#10"   # input untouched
    assert marked[0]["frame"]["provenance"] == {
        "processor": "atc+tp", "fallback": "atc+tp",
        "legacy_provenance": "claude-code:sess-1#10",
    }
    assert marked[0] is not atc_node
    assert marked[0]["node_id"] == "claude-code:sess-1:10"   # no experience => no re-id


# --------------------------------------------------------------------- frame / kernel inputs

def test_frame_carries_the_kernel_input_keys_the_engine_reads():
    result = process_experience(_load("experience_claude.json"), synthesizer=IdentitySynthesizer())
    for node in result.nodes:
        frame = node["frame"]
        assert frame["modality"] == "agent-trajectory"
        assert frame["role"] in ("user", "assistant", "tool", "session")
        assert frame["terminal_state"] == "resolved"      # outcome event says "task complete"
        assert isinstance(frame["trajectory_class"], str) and frame["trajectory_class"]

    # Tool steps never reach extraction (`source_filter`), so no unit has a tool call. Such a
    # unit must not carry an empty `tools` -- the engine treats an absent signal as neutral
    # (K3), while a present-but-empty list is a different code path.
    assert all("tools" not in node["frame"] for node in result.nodes)


def test_terminal_state_is_neutral_when_no_outcome_event_resolves_the_turn():
    experience = {
        "src": "claude-code", "sid": "sess-open", "receivedAt": "2026-01-01T00:00:00Z",
        "events": [{"seq": 1, "ts": "2026-01-01T00:00:00Z", "kind": "msg", "role": "user",
                    "text": "please investigate the flaky login test in auth.py"}],
    }
    result = process_experience(experience, synthesizer=IdentitySynthesizer())
    assert result.nodes[0]["frame"]["terminal_state"] == ""


# ------------------------------------------------------------------ supersession

def _atc_node(src: str, sid: str, seq: int, text: str) -> dict:
    """An ATC-shaped node: `{src}:{sid}:{seq}` id, `metadata.seq`, string provenance."""
    return {"node_id": f"{src}:{sid}:{seq}", "text": text, "timestamp": "2026-07-16T09:00:00Z",
            "members": [], "frame": {"class": "semantic", "provenance": f"{src}:{sid}#{seq}"},
            "metadata": {"src": src, "sid": sid, "seq": seq}}


def test_owned_unit_prefixes_cover_every_claim_unit():
    result = process_experience(_load("experience_claude.json"), synthesizer=IdentitySynthesizer())
    assert result.owned_unit_prefixes == [
        "claude-code:sess-cc-1:12-12#",
        "claude-code:sess-cc-1:13-19#",
        "claude-code:sess-cc-1:20-20#",
    ]
    for node in result.nodes:
        assert any(node["node_id"].startswith(p) for p in result.owned_unit_prefixes)


def test_owned_unit_prefixes_are_reported_on_a_cache_hit_too(tmp_path):
    """A replay that skips synthesis is still authoritative for its id space -- otherwise
    supersession silently stops happening on exactly the idempotent path."""
    experience = _load("experience_claude.json")
    store = LocalArtifactStore(root=tmp_path)
    first = process_experience(experience, synthesizer=IdentitySynthesizer(), artifact_store=store)
    second = process_experience(experience, synthesizer=IdentitySynthesizer(), artifact_store=store)

    assert second.from_cache is True
    assert second.owned_unit_prefixes == first.owned_unit_prefixes


def test_mark_as_fallback_reids_degraded_nodes_into_the_wpc_unit_id_space():
    experience = _load("experience_claude.json")
    nodes = [_atc_node("claude-code", "sess-cc-1", seq, f"step {seq}")
             for seq in (12, 13, 14, 19)]
    marked = mark_as_fallback(nodes, experience=experience)

    assert [n["node_id"] for n in marked] == [
        "claude-code:sess-cc-1:12-12#0",    # its own unit
        "claude-code:sess-cc-1:13-14#0",    # both assistant events share one unit...
        "claude-code:sess-cc-1:13-14#1",    # ...so they take distinct slots in it
        "claude-code:sess-cc-1:19-19#0",
    ]
    assert marked[1]["frame"]["provenance"]["superseded_node_id"] == "claude-code:sess-cc-1:13"
    assert all(n["frame"]["provenance"]["fallback"] == "atc+tp" for n in marked)
    assert [n["node_id"] for n in nodes] == [        # input untouched
        "claude-code:sess-cc-1:12", "claude-code:sess-cc-1:13",
        "claude-code:sess-cc-1:14", "claude-code:sess-cc-1:19"]


def test_fallback_node_whose_event_was_dropped_as_noise_keeps_its_legacy_id():
    """seq 11 is a `<system-reminder>` the WPC segmenter drops, so NO unit owns it. Re-iding it
    would invent an id in a namespace nothing is authoritative for."""
    experience = _load("experience_claude.json")
    marked = mark_as_fallback([_atc_node("claude-code", "sess-cc-1", 11, "reminder")],
                              experience=experience)
    assert marked[0]["node_id"] == "claude-code:sess-cc-1:11"
    assert "superseded_node_id" not in marked[0]["frame"]["provenance"]


def test_reprocessing_a_degraded_window_supersedes_instead_of_duplicating():
    experience = _load("experience_claude.json")

    # 1. The degraded sweep: ATC+TP nodes, one per event, re-ided onto the unit id space.
    degraded = mark_as_fallback(
        [_atc_node("claude-code", "sess-cc-1", seq, f"step {seq}")
         for seq in (12, 13, 14, 15, 16, 17, 18, 19, 20)],
        experience=experience)
    stored = [n["node_id"] for n in degraded]
    assert len(stored) == 9

    # 2. The reprocess: the (here stubbed) LLM path over the same landed bytes.
    reprocessed = process_experience(experience, synthesizer=IdentitySynthesizer())
    new_ids = [n["node_id"] for n in reprocessed.nodes]

    # The degraded path segments every step, tools included; the LLM path never sees the tool
    # steps, so the agent prose around them is one unit (13-19) there. The user and outcome
    # units overwrite in place, and everything else the degraded sweep stored is retracted,
    # the tool steps' slots included -- no duplicate rows either way.
    assert set(new_ids) & set(stored) == {"claude-code:sess-cc-1:12-12#0",
                                          "claude-code:sess-cc-1:20-20#0"}
    assert reprocessed.stale_node_ids(stored) == [
        "claude-code:sess-cc-1:13-14#0",
        "claude-code:sess-cc-1:13-14#1",
        "claude-code:sess-cc-1:15-18#0",
        "claude-code:sess-cc-1:15-18#1",
        "claude-code:sess-cc-1:15-18#2",
        "claude-code:sess-cc-1:15-18#3",
        "claude-code:sess-cc-1:19-19#0",
    ]
    # Together: overwrite ∪ retract accounts for every stored node, so nothing is orphaned.
    assert set(stored) <= set(new_ids) | set(reprocessed.stale_node_ids(stored))


def test_stale_node_ids_never_touches_ids_outside_the_owned_prefixes():
    experience = _load("experience_claude.json")
    result = process_experience(experience, synthesizer=IdentitySynthesizer())
    foreign = ["claude-code:sess-OTHER:13-14#0", "claude-code:sess-cc-1:99-99#0"]
    assert result.stale_node_ids(foreign) == []


# ------------------------------------------------------------- float `seq` (numeric-seq producers)

def _float_seq(experience: dict) -> dict:
    out = json.loads(json.dumps(experience))
    for ev in out["events"]:
        if "seq" in ev:
            ev["seq"] = float(ev["seq"])
    return out


def test_float_seqs_produce_the_same_nodes_as_int_seqs():
    """Regression: an int-only seq filter collapsed every unit to `0-0`, so the second unit
    re-raised `duplicate node_id ...:0-0#0` and the whole turn fell back to ATC+TP. Any
    finite-numeric seq must land the identical id space."""
    experience = _load("experience_claude.json")
    ints = process_experience(experience, synthesizer=IdentitySynthesizer())
    floats = process_experience(_float_seq(experience), synthesizer=IdentitySynthesizer())

    assert [n["node_id"] for n in floats.nodes] == [n["node_id"] for n in ints.nodes]
    assert floats.owned_unit_prefixes == ints.owned_unit_prefixes
    assert floats.rejected == []
    # The anti-fabrication invariant needs real source seqs, not an empty list.
    assert all(n["frame"]["provenance"]["source_seqs"] for n in floats.nodes)
    assert ([n["frame"]["provenance"]["source_seqs"] for n in floats.nodes]
            == [n["frame"]["provenance"]["source_seqs"] for n in ints.nodes])


def test_fallback_reid_maps_a_float_metadata_seq_onto_its_unit():
    """The supersession contract depends on the fallback re-id resolving a node's seq
    to its owning unit prefix -- an int-only guard here would leave float-seq producers'
    degraded nodes un-re-ided, so nothing would overwrite in place on reprocess."""
    experience = _float_seq(_load("experience_claude.json"))
    node = _atc_node("claude-code", "sess-cc-1", 12, "step 12")
    node["metadata"]["seq"] = 12.0
    marked = mark_as_fallback([node], experience=experience)
    assert marked[0]["node_id"] == "claude-code:sess-cc-1:12-12#0"


# --------------------------------------------------------------- the grounding posture

def test_the_grounding_default_records_rather_than_enforces():
    assert WpcConfig().grounding == "record"


def test_an_ungrounded_claim_survives_by_default_and_is_stamped():
    """The other half: recording is only honest if the stamp actually lands, or a consumer
    cannot tell an attested claim from an unattested one."""
    experience = _load("experience_claude.json")

    class Paraphraser:
        """Emits text the lexical gate cannot attest -- the ordinary restatement shape."""
        model = "paraphrase-1"

        def synthesize(self, unit, context=()):
            from cognition.ng_wpc_p.synthesizer import SynthesisResult, SynthesizedClaim
            return SynthesisResult(claims=[SynthesizedClaim(
                text="Entirely unattested prose about unrelated infrastructure and pipelines.",
                cls="semantic", source_seqs=list(unit.seqs))])

    result = process_experience(experience, synthesizer=Paraphraser())

    assert result.nodes, "the default no longer discards an ungrounded claim"
    assert result.ungrounded, "but the verdict is still recorded"
    assert all(n["frame"]["provenance"]["grounded"] is False for n in result.nodes)
    assert result.rejected == [], "recording is not rejecting"


def test_enforce_is_still_available_for_the_day_the_gate_does_entailment():
    experience = _load("experience_claude.json")

    class Paraphraser:
        model = "paraphrase-1"

        def synthesize(self, unit, context=()):
            from cognition.ng_wpc_p.synthesizer import SynthesisResult, SynthesizedClaim
            return SynthesisResult(claims=[SynthesizedClaim(
                text="Entirely unattested prose about unrelated infrastructure and pipelines.",
                cls="semantic", source_seqs=list(unit.seqs))])

    result = process_experience(experience, synthesizer=Paraphraser(),
                               cfg=WpcConfig(model="paraphrase-1", grounding="enforce"))

    assert result.nodes == []
    assert result.rejected and all(r.reason == "ungrounded" for r in result.rejected)


# ------------------------------------------------- A windowed pass supersedes compact
class _TurnIdentity(IdentitySynthesizer):
    granularity = "turn"


def _compact_ids(experience, synthesizer):
    return [node["node_id"] for node in process_experience(experience, synthesizer=synthesizer).nodes]


@pytest.mark.parametrize("compact", [IdentitySynthesizer(), _TurnIdentity()], ids=["unit", "turn"])
def test_a_windowed_pass_marks_every_compact_id_of_the_experience_stale(compact):
    experience = _load("experience_claude.json")
    stored = _compact_ids(experience, compact)
    assert any(not re.search(r":(\d+)-\1#", node_id) for node_id in stored), \
        "the fixture must have a multi-event compact unit, or per-seq windows would overwrite it"
    windowed = process_experience(experience, synthesizer=IdentitySynthesizer(), windowed=True)
    assert windowed.windowed and not process_experience(experience, synthesizer=compact).windowed
    assert not set(windowed.superseded_prefixes) & set(windowed.owned_unit_prefixes)
    emitted = {node["node_id"] for node in windowed.nodes}
    assert windowed.stale_node_ids(stored) == sorted(set(stored) - emitted)
    assert set(windowed.stale_node_ids(stored)) >= {i for i in stored if not re.search(r":(\d+)-\1#", i)}


def test_superseded_prefixes_stay_inside_the_experience_and_survive_a_cache_hit(tmp_path):
    experience = _load("experience_claude.json")
    store = LocalArtifactStore(root=tmp_path)
    first = process_experience(experience, synthesizer=IdentitySynthesizer(), windowed=True, artifact_store=store)
    second = process_experience(experience, synthesizer=IdentitySynthesizer(), windowed=True, artifact_store=store)
    assert second.from_cache and second.superseded_prefixes == first.superseded_prefixes != []
    assert second.windowed
    foreign = ["claude-code:sess-OTHER:12-19#0", "claude-code:sess-cc-1:99-120#0", "claude-code:sess-cc-1:1-19#0"]
    assert first.stale_node_ids(foreign) == []
    # A capture pass also supersedes the compact space an earlier release wrote, and
    # still never reaches another session or another experience's seq range.
    captured = process_experience(experience, synthesizer=IdentitySynthesizer())
    assert not captured.windowed and captured.stale_node_ids(foreign) == []
