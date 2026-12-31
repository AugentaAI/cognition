"""Only exhausted output budgets partition the conversation renderer’s actual source windows."""
import copy
import json
from contextlib import contextmanager
from threading import BoundedSemaphore

import pytest

from cognition.ng_wpc_p import IdentitySynthesizer, LlmSynthesizer, WpcConfig, process_experience
from cognition.ng_wpc_p.artifacts import LocalArtifactStore
from cognition.ng_wpc_p.conversation import (
    ADJACENT_CONTEXT_CHARS, CLAIMS_PER_WINDOW, CONVERSATION_WINDOWS_VERSION,
    MAX_SUBDIVISION_DEPTH, MIN_SUBWINDOW_CHARS, conversation_cache_granularity,
    conversation_windows, render_window_text, subdivide_window,
)
from cognition.ng_wpc_p.parallel import SynthesisCancelled
from cognition.ng_wpc_p.synthesizer import SynthesisError, SynthesisResult, SynthesizedClaim


def experience(text, seq=17, **extra):
    return {"src": "service", "sid": "adaptive", "receivedAt": "2026-10-14T00:00:00Z",
            "events": [{"seq": seq, "text": text, "role": "user", "kind": "msg", **extra}]}


class BudgetSynthesizer:
    granularity = "turn"
    backend = "bounded-test"

    def __init__(self, ceiling):
        self.ceiling = ceiling
        self.calls = []
        self.leaves = []

    def synthesize(self, unit, context=()):
        assert not context
        self.calls.append(copy.deepcopy(unit))
        if len(unit.joined_text()) > self.ceiling:
            raise SynthesisError("output_token_ceiling", "finite test output budget", attempts=4)
        self.leaves.append(copy.deepcopy(unit))
        return SynthesisResult([SynthesizedClaim(unit.joined_text(), "semantic", unit.seqs)])

    def source_text(self, unit):
        return render_window_text(unit)


def primary(nodes):
    return [node["metadata"]["source_spans"][0] for node in nodes]


def test_multilevel_subdivision_has_exact_primary_coverage_bounded_truthful_context_and_order():
    text = "α🙂" * 3100  # Includes a second original window; offsets count Python source characters.
    synth = BudgetSynthesizer(400)
    batches = []
    result = process_experience(experience(text), synthesizer=synth, windowed=True,
                                concurrency=2, on_batch=lambda index, nodes: batches.append((index, nodes)))
    assert "".join(unit.events[0]["text"] for unit in synth.leaves
                   if unit.slice_index == 0) == text[:6000]
    assert len([unit for unit in synth.calls if unit.slice_index == 0]) == 31
    assert [span["start"] for span in primary(result.nodes)] == list(range(0, 6000, 375)) + [6000]
    assert [span["end"] for span in primary(result.nodes)] == list(range(375, 6001, 375)) + [6200]
    for unit in synth.leaves:
        for event, span in zip(unit.events + unit.context_events, unit.source_spans + unit.context_spans):
            assert event["text"] == text[span["start"]:span["end"]]
            assert span["seq"] == 17
            assert event["text"] in render_window_text(unit)
        assert all(len(event["text"]) <= ADJACENT_CONTEXT_CHARS for event in unit.context_events)
    ids = [node["node_id"] for node in result.nodes]
    assert len(ids) == len(set(ids)) == 17
    assert all(node["frame"]["provenance"].get("grounded", True) for node in result.nodes)
    assert {node["node_id"] for _, block in batches for node in block} == set(ids)
    assert result.nodes[-1]["node_id"] == f"service:adaptive:17-17#{CLAIMS_PER_WINDOW}"
    repeated = process_experience(experience(text), synthesizer=BudgetSynthesizer(400), windowed=True)
    assert result == repeated


def test_sentence_boundary_preserves_conditional_and_offsets_without_dropping_whitespace():
    before = "Routing compares workspace scopes before accepting credentials. " * 10
    condition = "If the token is expired, the authentication service rejects the request. "
    text = before + condition + "The workspace records every successful authenticated request. " * 10
    root = conversation_windows(experience(text)["events"])[0]
    children = subdivide_window(root)
    assert children is not None
    assert "".join(child.events[0]["text"] for child in children) == text
    assert any(condition in child.events[0]["text"] for child in children)
    assert children[0].events[0]["text"].endswith(". ")
    assert children[0].source_spans[0]["end"] == children[1].source_spans[0]["start"]


def test_adjacent_context_is_attested_but_unshown_parent_words_are_not():
    # No boundaries near the midpoint: the conditional deliberately straddles it.
    text = "a" * 550 + "authentication rejects expired credentials" + "b" * 609
    children = subdivide_window(conversation_windows(experience(text)["events"])[0])
    assert "expired" in render_window_text(children[0]) and "credentials" in render_window_text(children[0])
    assert all(len(part["text"]) <= 128 for child in children for part in child.context_events)

    class CrossLeaf(BudgetSynthesizer):
        def synthesize(self, unit, context=()):
            result = super().synthesize(unit, context)
            if unit.source_spans[0]["start"] == 0:
                result.claims = [SynthesizedClaim("marmalade", "semantic", unit.seqs)]
            return result

    raw = experience("x" * 900 + " marmalade " + "y" * 290)
    recorded = process_experience(raw, synthesizer=CrossLeaf(700), windowed=True)
    first = recorded.nodes[0]
    assert first["frame"]["provenance"]["grounded"] is False
    assert first["metadata"]["source_spans"][-1]["end"] < 900
    enforced = process_experience(raw, synthesizer=CrossLeaf(700), windowed=True,
                                  cfg=WpcConfig(grounding="enforce"))
    assert all(node["text"] != "marmalade" for node in enforced.nodes)
    assert enforced.rejected


def test_tool_steps_never_reach_a_window_or_its_subwindows():
    raw = experience('arguments: ' + '{"path":"config.json"} ' * 220, seq=20, role="assistant",
                     kind="tool", tool_calls=[{"id": "read", "function": {"name": "Read"}}])
    raw["events"].append({"seq": 21, "text": "result: " + "Configuration includes an expiry policy. " * 160,
                          "role": "tool", "kind": "tool", "tool_name": "Read", "tool_call_id": "read"})
    raw["events"].append({"seq": 22, "text": "The expiry policy is set in config.json. " * 160,
                          "role": "assistant", "kind": "msg"})
    synth = BudgetSynthesizer(900)
    result = process_experience(raw, synthesizer=synth, windowed=True)
    assert len(synth.leaves) > 1 and all(unit.seqs == [22] for unit in synth.calls)
    assert "".join(unit.events[0]["text"] for unit in synth.leaves) == raw["events"][2]["text"]
    assert all(not unit.related for unit in synth.calls)
    assert {span["index"] for node in result.nodes for span in node["metadata"]["source_spans"]} == {2}
    # Both tool steps still own their id space, so a reprocess retracts what they once formed.
    assert result.owned_unit_prefixes == [f"service:adaptive:{seq}-{seq}#" for seq in (20, 21, 22)]


def test_append_delta_parallelism_and_cache_version_keep_adaptive_identities(tmp_path):
    raw = experience("expiry " * 1400)
    raw.update(org="org-adaptive", workspace="ws-adaptive",
               routing={"orgId": "org-adaptive", "workspaceId": "ws-adaptive"})
    full = {**raw, "events": [{"seq": 1, "text": "Earlier source observation", "role": "user"}] + raw["events"]}
    delta = {**raw, "events": raw["events"] + [{"seq": 18, "text": "Later observation", "role": "user"}]}
    ids = lambda report: [node["node_id"] for node in report.nodes if node["frame"]["provenance"]["source_seqs"] == [17]]
    assert ids(process_experience(full, synthesizer=BudgetSynthesizer(1000), windowed=True, concurrency=3)) == ids(
        process_experience(delta, synthesizer=BudgetSynthesizer(1000), windowed=True))
    store = LocalArtifactStore(root=tmp_path)
    old = [{"old": "cw4 cached output must not bypass exact source encoding"}]
    cfg = WpcConfig()
    store.save(raw, old, prompt_version=cfg.prompt_version, model=cfg.model, granularity="window:cw4")
    synth = BudgetSynthesizer(1000)
    first = process_experience(raw, synthesizer=synth, windowed=True, artifact_store=store)
    count = len(synth.calls)
    second = process_experience(raw, synthesizer=synth, windowed=True, artifact_store=store)
    assert not first.from_cache and second.from_cache and count == len(synth.calls)
    assert first.nodes == second.nodes
    assert CONVERSATION_WINDOWS_VERSION == "cw8"


@pytest.mark.parametrize("code", ["no_json_object", "provider_incomplete", "malformed_response"])
def test_other_failures_and_ordinary_capture_are_not_subdivided(code):
    class Failure(BudgetSynthesizer):
        def synthesize(self, unit, context=()):
            self.calls.append(unit)
            raise SynthesisError(code, "original failure", attempts=4)
    synth = Failure(1)
    with pytest.raises(SynthesisError) as error:
        process_experience(experience("text " * 1500), synthesizer=synth, windowed=True)
    assert error.value.code == code and len(synth.calls) == 1
    ordinary = BudgetSynthesizer(1)
    with pytest.raises(SynthesisError, match="finite test output budget"):
        process_experience(experience("text " * 1500), synthesizer=ordinary)
    assert len(ordinary.calls) == 1
    unchanged = experience("The authentication service checks token expiry before accepting this request.")
    assert process_experience(unchanged, synthesizer=IdentitySynthesizer()).nodes == process_experience(
        unchanged, synthesizer=IdentitySynthesizer(), windowed=False).nodes


def test_exhausted_bounds_propagate_original_failure_and_never_save_partial_artifact(tmp_path):
    raw = experience("x" * 6000)
    synth, store = BudgetSynthesizer(1), LocalArtifactStore(root=tmp_path)
    with pytest.raises(SynthesisError) as error:
        process_experience(raw, synthesizer=synth, windowed=True, artifact_store=store)
    assert error.value.code == "output_token_ceiling" and error.value.attempts == 4
    assert len(synth.calls) == MAX_SUBDIVISION_DEPTH + 1
    assert synth.calls[-1].subdivision_depth == MAX_SUBDIVISION_DEPTH
    cfg = WpcConfig()
    assert store.load(raw, prompt_version=cfg.prompt_version, model=cfg.model, granularity=conversation_cache_granularity(synth)) is None
    assert subdivide_window(conversation_windows(experience("x" * (2 * MIN_SUBWINDOW_CHARS - 1))["events"])[0]) is None


def test_subdivision_releases_shared_limiter_and_checks_cancellation_before_child_calls():
    class CancelOnFailure(BudgetSynthesizer):
        def synthesize(self, unit, context=()):
            try:
                return super().synthesize(unit, context)
            finally:
                cancelled[0] = True
    cancelled = [False]
    class SharedLimiter:
        def __init__(self):
            self.semaphore = BoundedSemaphore(1)

        @contextmanager
        def model_call(self):
            assert self.semaphore.acquire(timeout=1), "recursive recovery held the shared limiter"
            try:
                yield
            finally:
                self.semaphore.release()

    limiter = SharedLimiter()
    synth = CancelOnFailure(1)
    with pytest.raises(SynthesisCancelled):
        process_experience(experience("x" * 6000), synthesizer=synth, windowed=True,
                            limiter=limiter, cancelled=lambda: cancelled[0])
    assert len(synth.calls) == 1
    # A cancelled request did not close/hold the process-wide semaphore.
    assert process_experience(experience("valid source"), synthesizer=BudgetSynthesizer(100),
                              windowed=True, limiter=limiter).nodes


def test_actual_llm_retries_exhaust_before_adapting_and_never_accept_cutoff_json():
    from cognition.ng_wpc_p.turn_render import render_turn_messages

    rendered, posts = [], []

    def render(unit, context, prompt_version):
        rendered.append(unit)
        return render_turn_messages(unit, context, prompt_version)

    def post(url, body, headers, timeout):
        unit = rendered[-1]
        posts.append((unit.source_spans[0]["start"], unit.source_spans[0]["end"], body["max_tokens"]))
        # Even a syntactically complete JSON object is unusable when the
        # provider says it stopped at its output limit.
        failure = len(unit.events[0]["text"]) > 800
        content = json.dumps({"claims": [{"text": "cutoff output must never become a claim" if failure
                                        else unit.events[0]["text"], "class": "semantic", "source_seqs": unit.seqs}]})
        return {"choices": [{"finish_reason": "length" if failure else "stop", "message": {"content": content}}]}

    synth = LlmSynthesizer(endpoint="https://model.invalid/v1", api_key="offline", granularity="turn",
                           max_tokens=4096, parse_retries=3, retries=0, render=render, _post=post)
    result = process_experience(experience("x" * 2400), synthesizer=synth, windowed=True)
    assert [(unit.source_spans[0]["start"], unit.source_spans[0]["end"]) for unit in rendered] == [
        (0, 2400), (0, 1200), (0, 600), (600, 1200), (1200, 2400), (1200, 1800), (1800, 2400)]
    assert len(posts) == 3 * 4 + 4  # Three budget failures exhaust four attempts each; four successful leaves.
    assert {ceiling for _, _, ceiling in posts} == {4096}
    assert len(result.nodes) == 4 and all("cutoff output" not in node["text"] for node in result.nodes)
