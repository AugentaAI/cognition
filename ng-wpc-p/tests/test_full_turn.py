"""Full-turn requests keep their prompt and source provenance across formation paths."""
import json

import pytest

from cognition.ng_wpc_p import WpcConfig, process_experience, prompts
from cognition.ng_wpc_p.artifacts import LocalArtifactStore
from cognition.ng_wpc_p.llm_synthesizer import LlmSynthesizer
from cognition.ng_wpc_p.synthesizer import SynthesisError
from cognition.ng_wpc_p.turns import agent_turns
from cognition.ng_wpc_p.turns import bounded_agent_turns
from cognition.ng_wpc_p.input_budget import prompt_token_bound


def events():
    # Prose only: the source filter drops tool activity before any unit forms, so the
    # oversized step these tests need is an agent message quoting the log, not a tool result.
    return [
        {"seq": 1, "turn": 7, "kind": "msg", "role": "user", "text": "Check the workflow failure."},
        {"seq": 2, "turn": 7, "kind": "msg", "role": "assistant",
         "text": "[thinking] Inspect the complete workflow log before deciding the cause."},
        {"seq": 3, "turn": 7, "kind": "msg", "role": "assistant",
         "text": "The agent pasted the complete workflow log below."},
        {"seq": 4, "turn": 7, "kind": "msg", "role": "assistant",
         "text": "START " + "A recorded workflow log line.\n" * 2000 + " END"},
        {"seq": 5, "turn": 7, "kind": "msg", "role": "assistant",
         "text": "The workflow failed because the dependency lock was stale."},
    ]


def experience(source=None):
    return {"src": "claude-code", "sid": "full-turn", "receivedAt": "2026-11-04T12:00:00Z",
            "routing": {"orgId": "org-1", "workspaceId": "ws-1"},
            "events": events() if source is None else source}


def synth(sent):
    def post(url, body, headers, timeout):
        sent.append(body)
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "claims": [{"text": "The workflow failed because the dependency lock was stale.",
                        "class": "episodic", "source_seqs": [1, 4, 5]}],
            "dropped_as_noise": [2, 3]})}}]}
    return LlmSynthesizer(endpoint="https://model.invalid/v1", api_key="offline", _post=post,
                          retries=0, parse_retries=0, runaway_chars=0)


@pytest.mark.parametrize("windowed", [False, True])
def test_full_turn_over_the_old_budget_is_one_request_with_the_selected_prompt(windowed):
    sent = []
    report = process_experience(experience(), synthesizer=synth(sent), full_turn=True,
                                windowed=windowed, cfg=WpcConfig(pack_tokens=100))
    assert len(sent) == 1
    system, user = sent[0]["messages"]
    assert system["content"] == prompts.get_prompt("v7-window" if windowed else "v7")
    assert user["content"].endswith(prompts.trailer("v7-window" if windowed else "v7"))
    for event in events():
        assert event["text"] in user["content"]
    node = report.nodes[0]
    assert node["frame"]["provenance"]["source_seqs"] == [1, 4, 5]
    assert node["node_id"] == "claude-code:full-turn:1-5#0"
    if windowed:
        assert [span["seq"] for span in node["metadata"]["source_spans"]] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("windowed", [False, True])
def test_full_turn_cache_replays_and_supersedes_previous_span_claims(tmp_path, windowed):
    store, sent = LocalArtifactStore(tmp_path), []
    backend = synth(sent)
    old = process_experience(experience(), synthesizer=backend, artifact_store=store, windowed=windowed)
    sent.clear()
    first = process_experience(experience(), synthesizer=backend, artifact_store=store,
                               windowed=windowed, full_turn=True)
    replay = process_experience(experience(), synthesizer=backend, artifact_store=store,
                                windowed=windowed, full_turn=True)
    assert len(sent) == 1 and not first.from_cache and replay.from_cache
    assert replay.nodes == first.nodes
    old_ids = [node["node_id"] for node in old.nodes]
    new_ids = {node["node_id"] for node in first.nodes}
    assert set(old_ids) - new_ids
    assert first.stale_node_ids(old_ids) == sorted(set(old_ids) - new_ids)
    assert first.stale_node_ids(["claude-code:other:1-5#0", "claude-code:full-turn:5-9#0"]) == []


@pytest.mark.parametrize("windowed", [False, True])
def test_turn_boundaries_use_user_messages_and_capture_ordinals(windowed):
    source = [{"seq": 0, "kind": "msg", "role": "system", "text": "The repository uses the auth suite."}]
    source += events()[:2]
    source += [{"seq": 3, "turn": 7, "kind": "tool", "role": "user", "text": "Tool output stays here."},
               {"seq": 4, "turn": 8, "kind": "msg", "role": "assistant", "text": "A new captured turn starts here."},
               {"seq": 5, "role": "user", "text": "Another user request starts here."}]
    units = agent_turns(source, windowed=windowed)
    assert [unit.seqs for unit in units] == [[0, 1, 2, 3], [4], [5]]
    # process_experience forms turns over the filtered source: the tool step is gone.
    from cognition.ng_wpc_p.source_filter import extraction_sources
    filtered = agent_turns([event for _, event in extraction_sources(source)], windowed=windowed)
    assert [unit.seqs for unit in filtered] == [[0, 1, 2], [4], [5]]
    sent = []
    process_experience(experience(source), synthesizer=synth(sent), full_turn=True, windowed=windowed)
    assert len(sent) == 3
    for request, unit in zip(sent, filtered):
        content = request["messages"][1]["content"]
        assert all(event["text"] in content for event in unit.events)
        assert all(event["text"] not in content for event in source if event not in unit.events)
    # A capture ordinal is authoritative, including several user messages in that turn.
    source[-1]["turn"] = 8
    assert [unit.seqs for unit in agent_turns(source, windowed=windowed)] == [[0, 1, 2, 3], [4, 5]]


@pytest.mark.parametrize("windowed", [False, True])
def test_full_turn_output_failure_recovers_losslessly_after_trying_the_complete_turn(windowed):
    class FailingSynth:
        granularity = "turn"
        calls = []
        def synthesize(self, unit, context):
            self.calls.append(unit)
            if unit.extraction_formation == "turn":
                raise SynthesisError("output_token_ceiling", "full turn exceeded output budget")
            from cognition.ng_wpc_p.synthesizer import SynthesisResult
            return SynthesisResult(dropped_as_noise=unit.seqs)

    backend = FailingSynth()
    source = events()
    process_experience(experience(source), synthesizer=backend, full_turn=True, windowed=windowed)
    assert backend.calls[0].seqs == [1, 2, 3, 4, 5]
    leaves = backend.calls[1:]
    assert leaves and all(unit.extraction_formation == "window" for unit in leaves)
    for event in source:
        assert "".join(unit.events[0]["text"] for unit in leaves if unit.seqs == [event["seq"]]) == event["text"]
    assert all(span["index"] == event["seq"] - 1 for unit in leaves
               for event, span in zip(unit.events, unit.source_spans))


@pytest.mark.parametrize("windowed", [False, True])
def test_context_budget_splits_only_the_oversized_turn_without_losing_source(windowed):
    source = events() + [
        {"seq": 6, "turn": 8, "kind": "msg", "role": "user", "text": "Check the next workflow."},
        {"seq": 7, "turn": 8, "kind": "msg", "role": "assistant", "text": "The next workflow passed all checks."},
    ]
    sent, budget = [], 18000
    backend = synth(sent)
    units = bounded_agent_turns(source, windowed=windowed, input_tokens=budget, render=backend.render)
    assert len(units) > 2
    assert units[-1].seqs == [6, 7], "the fitting turn must remain complete"
    assert all(not ({6, 7} & set(unit.seqs)) for unit in units[:-1]), "never mix turns"
    slices = [(unit, span) for unit in units for span in getattr(unit, "source_spans", []) if span["seq"] == 4]
    assert slices and all(span["index"] == 3 for _, span in slices)
    assert "".join(unit.events[0]["text"] for unit, _ in slices) == source[3]["text"]
    assert slices[0][1]["start"] == 0 and slices[-1][1]["end"] == len(source[3]["text"])
    assert all(left[1]["end"] == right[1]["start"] for left, right in zip(slices, slices[1:]))

    process_experience(experience(source), synthesizer=backend, full_turn=True, windowed=windowed,
                       cfg=WpcConfig(turn_input_tokens=budget))
    assert len(sent) == len(units)
    assert all(prompt_token_bound(body["messages"], unit.seqs) <= budget
               for body, unit in zip(sent, units))
    if windowed:
        assert all(body["messages"][0]["content"] == prompts.get_prompt("v7-window") for body in sent)


def test_two_fitting_turns_are_kept_separate_even_when_their_combined_input_fits():
    source = events()[:2] + [
        {"seq": 6, "turn": 8, "kind": "msg", "role": "user", "text": "Check the next workflow."},
        {"seq": 7, "turn": 8, "kind": "msg", "role": "assistant", "text": "The next workflow passed all checks."},
    ]
    sent = []
    backend = synth(sent)
    process_experience(experience(source), synthesizer=backend, full_turn=True, windowed=True,
                       cfg=WpcConfig(turn_input_tokens=20000))
    assert len(sent) == 2
    assert source[0]["text"] in sent[0]["messages"][1]["content"]
    assert source[2]["text"] not in sent[0]["messages"][1]["content"]
    assert source[2]["text"] in sent[1]["messages"][1]["content"]


def test_dense_unicode_that_passes_the_old_prose_estimate_is_bounded_losslessly():
    from cognition.ng_wpc_p.input_budget import estimate_prompt_tokens
    source = [{"seq": 1, "turn": 1, "role": "user", "text": "漢🙂1_β" * 2000}]
    backend, budget = synth([]), 18000
    whole = agent_turns(source, windowed=True)[0]
    messages = backend.render(whole, (), "v7")
    assert estimate_prompt_tokens(messages) < budget < prompt_token_bound(messages, whole.seqs)
    units = bounded_agent_turns(source, windowed=True, input_tokens=budget, render=backend.render)
    assert len(units) > 1
    assert "".join(unit.events[0]["text"] for unit in units) == source[0]["text"]
    assert all(prompt_token_bound(backend.render(unit, (), "v7"), unit.seqs) <= budget for unit in units)


def test_exhausted_full_turn_recovery_is_finite_and_does_not_cache_partial_claims(tmp_path):
    from cognition.ng_wpc_p.conversation import MAX_SUBDIVISION_DEPTH
    class Failure:
        granularity = "turn"
        calls = 0
        def synthesize(self, unit, context):
            self.calls += 1
            raise SynthesisError("output_token_ceiling", "no complete answer", attempts=3)
    backend = Failure()
    source = [{"seq": 1, "text": "x" * 6000, "role": "user"}]
    with pytest.raises(SynthesisError) as error:
        process_experience(experience(source), synthesizer=backend, full_turn=True, windowed=True,
                           artifact_store=LocalArtifactStore(tmp_path))
    assert error.value.attempts == 3 and backend.calls <= MAX_SUBDIVISION_DEPTH + 2
    assert not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize("code", ["provider_incomplete", "no_json_object", "malformed_response"])
def test_non_budget_failures_never_change_full_turn_formation(code):
    class Failure:
        granularity = "turn"
        calls = 0
        def synthesize(self, unit, context):
            self.calls += 1
            raise SynthesisError(code, "original failure")
    backend = Failure()
    with pytest.raises(SynthesisError) as error:
        process_experience(experience(), synthesizer=backend, full_turn=True, windowed=True)
    assert error.value.code == code and backend.calls == 1


def test_recovery_and_its_cache_replay_report_every_emitted_claim_namespace(tmp_path):
    from cognition.ng_wpc_p.synthesizer import SynthesisResult, SynthesizedClaim
    class Recovery:
        granularity = "turn"
        calls = 0
        def synthesize(self, unit, context):
            self.calls += 1
            if unit.extraction_formation == "turn":
                raise SynthesisError("output_token_ceiling", "try source windows")
            return SynthesisResult([SynthesizedClaim(unit.joined_text(), "semantic", unit.seqs)])
    backend = Recovery()
    exp = experience([{"seq": 1, "turn": 7, "role": "user", "text": "Service alpha retains logs for 47 days."},
                      {"seq": 2, "turn": 7, "role": "assistant", "text": "Service beta limits requests to 512 bytes."}])
    options = dict(synthesizer=backend, full_turn=True, windowed=True,
                   artifact_store=LocalArtifactStore(tmp_path))
    first = process_experience(exp, **options)
    replay = process_experience(exp, **options)
    assert first.nodes == replay.nodes and len(first.nodes) == 2
    assert backend.calls == 3 and replay.from_cache
    assert first.owned_unit_prefixes == replay.owned_unit_prefixes
    assert all(any(node["node_id"].startswith(prefix) for prefix in report.owned_unit_prefixes)
               for report in [first, replay] for node in report.nodes)
