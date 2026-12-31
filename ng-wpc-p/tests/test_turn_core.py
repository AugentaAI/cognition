from cognition.ng_wpc_p.core import process_experience, WpcConfig
from cognition.ng_wpc_p.synthesizer import SynthesisResult, SynthesizedClaim
from cognition.ng_wpc_p.artifacts import LocalArtifactStore, content_key
from cognition.ng_wpc_p.llm_synthesizer import LlmSynthesizer


def test_default_llm_sends_the_turn_in_one_request_without_its_tool_steps():
    import json
    from cognition.ng_wpc_p import prompts
    calls = []

    def post(url, body, headers, timeout):
        calls.append(body)
        return {"choices": [{"message": {"content": json.dumps({"claims": [{
            "text": "The workflow failed because the dependency lock was stale.",
            "class": "episodic", "source_seqs": [2, 3, 4]}]})}}]}

    synth = LlmSynthesizer(endpoint="https://openrouter.ai/api/v1", api_key="test", _post=post)
    result = process_experience(experience(), synthesizer=synth)

    assert len(calls) == 1
    assert calls[0]["messages"][0]["content"] == prompts.get_prompt("v7")
    rendered = calls[0]["messages"][1]["content"]
    assert rendered.endswith(prompts.trailer(prompts.DEFAULT_PROMPT_VERSION))
    assert "[seq 1 | user]" in rendered
    assert "[seq 4 | agent]" in rendered
    # The call and its result never reach the model (`source_filter`).
    assert "Bash" not in rendered and '"command":"logs"' not in rendered and "[tool_result]" not in rendered
    assert calls[0]["max_tokens"] == 8192
    # A cited seq the model was never shown is not provenance (`model_io._bound_seqs`).
    assert result.nodes[0]["frame"]["provenance"]["source_seqs"] == [4]
    assert result.nodes[0]["frame"]["provenance"]["granularity"] == "turn"


def experience():
    # Routed: the claims cache keys only under the Workspace the routing names.
    return {"src": "claude-code", "sid": "turn-test", "receivedAt": "2026-01-01T00:00:00Z",
            "routing": {"orgId": "org-1", "workspaceId": "ws-1"}, "events": [
        {"seq": 1, "kind": "msg", "role": "user", "text": "Check the workflow failure"},
        {"seq": 2, "kind": "tool", "role": "assistant", "tool_name": "Bash", "text": '[tool_use:Bash] {"command":"logs"}'},
        {"seq": 3, "kind": "tool", "role": "tool", "tool_status": "error", "text": "[tool_result] The workflow failed because the dependency lock was stale."},
        {"seq": 4, "kind": "msg", "role": "assistant", "text": "The workflow failed because the dependency lock was stale."},
    ]}


class TurnSynth:
    backend = "llm"
    granularity = "turn"
    def __init__(self):
        self.calls = []
    def synthesize(self, unit, context):
        self.calls.append((unit, context))
        return SynthesisResult(claims=[SynthesizedClaim(
            "The workflow failed because the dependency lock was stale.", "semantic", [4])])


def test_one_turn_call_and_prefix_with_cited_frames_and_grounding():
    synth = TurnSynth()
    result = process_experience(experience(), synthesizer=synth, cfg=WpcConfig(grounding="enforce"))
    assert len(synth.calls) == 1
    assert synth.calls[0][0].kind == "turn" and synth.calls[0][1] == ()
    assert result.owned_unit_prefixes == ["claude-code:turn-test:1-4#"]
    assert len(result.nodes) == 1 and result.ungrounded == []
    node = result.nodes[0]
    assert [event["seq"] for event in synth.calls[0][0].events] == [1, 4]
    assert node["frame"]["role"] == "assistant"
    assert "tools" not in node["frame"]
    assert node["frame"]["provenance"]["backend"] == "llm"
    assert node["frame"]["provenance"]["granularity"] == "turn"
    assert node["metadata"]["source_unit_kinds"] == ["assistant"]
    assert result.stale_node_ids([node["node_id"], "claude-code:turn-test:1-4#9"]) == ["claude-code:turn-test:1-4#9"]


def test_turn_cache_is_separate_from_unit_cache(tmp_path):
    store = LocalArtifactStore(tmp_path)
    store.save(experience(), [], prompt_version="v2", model="stub")
    synth = TurnSynth()
    first = process_experience(experience(), synthesizer=synth, artifact_store=store)
    second = process_experience(experience(), synthesizer=synth, artifact_store=store)
    assert first.nodes and not first.from_cache
    assert second.nodes == first.nodes and second.from_cache
    assert len(synth.calls) == 1
    assert content_key(experience(), prompt_version="v2", model="stub", granularity="turn") != content_key(
        experience(), prompt_version="v2", model="stub", granularity="unit")


def test_turn_llm_selects_render_and_budget_but_preserves_injected_renderer():
    from cognition.ng_wpc_p.turn_render import render_turn_messages
    synth = LlmSynthesizer(endpoint="https://example.test", api_key="test", granularity="turn", prompt_version="v3")
    assert synth.render is render_turn_messages
    assert synth.max_tokens == 8192
    custom = lambda *args: []
    assert LlmSynthesizer(endpoint="https://example.test", api_key="test", granularity="turn", render=custom).render is custom


def test_turn_resolver_defaults_and_explicit_unit_override(monkeypatch):
    from cognition.ng_wpc_p.llm_synthesizer import resolve_synthesizer
    monkeypatch.setenv("WPC_P_LLM_API_KEY", "test")
    monkeypatch.delenv("WPC_P_LLM_GRANULARITY", raising=False)
    monkeypatch.delenv("WPC_PROMPT_VERSION", raising=False)
    synth = resolve_synthesizer()
    assert synth.granularity == "turn" and synth.backend == "llm"
    assert synth.prompt_version == "v7"
    assert synth.max_tokens == 8192
    monkeypatch.setenv("WPC_P_LLM_GRANULARITY", "unit")
    monkeypatch.setenv("WPC_PROMPT_VERSION", "v2")
    legacy = resolve_synthesizer()
    assert (legacy.granularity, legacy.prompt_version, legacy.max_tokens) == ("unit", "v2", 4096)


def test_grounding_receives_exact_rendered_turn(monkeypatch):
    from cognition.ng_wpc_p import core
    from cognition.ng_wpc_p.turn_render import render_turn_text
    original = core.validate_nodes
    seen = {}
    def capture(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(core, "validate_nodes", capture)
    synth = TurnSynth()
    result = process_experience(experience(), synthesizer=synth)
    nid = result.nodes[0]["node_id"]
    assert seen["source_texts"][nid] == render_turn_text(synth.calls[0][0])
    assert seen["context_texts"][nid] == []


def test_synthetic_fixture_single_call_and_all_noise_no_call():
    import json
    from pathlib import Path
    raw = json.loads((Path(__file__).parent / "fixtures/experience_ops_session.json").read_text())
    synth = TurnSynth()
    result = process_experience(raw, synthesizer=synth)
    assert len(synth.calls) == 1 and len(result.owned_unit_prefixes) == 1
    raw["events"] = [{"seq": 1, "kind": "msg", "role": "assistant", "text": "The"}]
    synth = TurnSynth()
    assert not process_experience(raw, synthesizer=synth).nodes
    assert not synth.calls
