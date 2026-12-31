"""Exact source representation reduces repeated prompts, never source evidence."""
import copy
from dataclasses import replace
import hashlib
import json
import random

import pytest

from cognition.ng_wpc_p import (IdentitySynthesizer, LlmSynthesizer, WpcConfig,
                                conversation_cache_granularity, process_experience)
from cognition.ng_wpc_p.conversation import (CONVERSATION_WINDOWS_VERSION, conversation_windows,
                                            render_window_text, subdivide_window, window_literal_evidence)
from cognition.ng_wpc_p.artifacts import LocalArtifactStore
from cognition.ng_wpc_p.exact_source import (MAX_REPEAT_LITERAL_CHARS, encode_exact_source,
                                            expand_exact_source, render_encoded_source, source_chunks)
from cognition.ng_wpc_p.synthesizer import SynthesisError, SynthesisResult, SynthesizedClaim
from cognition.ng_wpc_p.turn_render import render_turn_text

POLICY = "The operations handbook records the checkout retry and escalation policy. "
STAMP = "2026-10-14T00:00:00Z"


def event(seq, text, **extra):
    return {"seq": seq, "text": text, "role": "user", "kind": "msg", "ts": STAMP, **extra}


def experience(events):
    return {"src": "service", "sid": "exact", "receivedAt": STAMP, "events": events}


def assert_partition(text, segments, *, offset=0):
    assert expand_exact_source(segments) == text
    assert segments[0].start == offset and segments[-1].end == offset + len(text)
    assert all(a.end == b.start for a, b in zip(segments, segments[1:]))
    for segment in segments:
        assert text[segment.start-offset:segment.end-offset] == segment.literal * segment.copies
        assert segment.end - segment.start == len(segment.literal) * segment.copies


@pytest.mark.parametrize("literal", [POLICY, "Unicode α🙂 retains tabs\tand spaces. ",
                                      "A result preserves its original CRLF.\r\n", "tool line 🙂\t\r\n"])
def test_exact_repeat_codec_reconstructs_original_unicode_whitespace_and_offsets(literal):
    text = "Original prefix. " + literal * 200 + "Tail has no final newline🙂"
    segments = encode_exact_source(text, offset=917)
    assert_partition(text, segments, offset=917)
    assert any(segment.copies == 200 and segment.literal == literal for segment in segments)


def test_near_match_negation_and_distinct_quantities_remain_shown_literal_evidence():
    text = POLICY * 100 + "The operations handbook does not permit a fourth retry. " + POLICY * 100
    segments = encode_exact_source(text)
    assert_partition(text, segments)
    assert "does not permit a fourth retry" in "".join(segment.literal for segment in segments)
    assert [segment.copies for segment in segments if segment.copies > 1] == [100, 100]
    assert encode_exact_source(("A retry has two attempts. " + "A retry has three attempts. ") * 100) is None
    assert encode_exact_source(("A retry has three attempts. " + "A retry has three attempts.  ") * 100) is None


def test_grouping_by_encoded_payload_preserves_long_unique_prefix_tail_and_every_primary_character():
    text = "distinct-prefix " * 1100 + POLICY * 1020 + " distinct-tail" * 1300
    chunks = source_chunks(text, max_chars=6000)
    assert len(chunks) > 2
    assert "".join(text[start:end] for start, end, _ in chunks) == text
    assert chunks[0][0] == 0 and chunks[-1][1] == len(text)
    for start, end, segments in chunks:
        assert len(render_encoded_source(segments)) <= 6000
        assert_partition(text[start:end], segments, offset=start)
    windows = conversation_windows([event(7, text)], exact_repeats=True)
    assert "".join(unit.events[0]["text"] for unit in windows) == text
    assert [unit.slice_index for unit in windows] == list(range(len(windows)))
    # A raw literal cut short by the payload budget ends on a word break.
    cut = [segment.literal for _, _, segments in chunks for segment in segments
           if segment.copies == 1 and segment.end < len(text) and segment.literal.startswith("distinct")]
    assert cut and all(literal.endswith(" ") for literal in cut)


def test_counted_fixture_shape_has_90_separate_exact_encoded_pages_not_1170_model_windows():
    events = [event(seq, f"Checkout policy page {seq}: retry payment webhooks three times before alerting the operator. "
                    + POLICY * 1020) for seq in range(90)]
    raw = conversation_windows(events)
    encoded = conversation_windows(events, exact_repeats=True)
    assert len(raw) == 1170 and len(encoded) == 90
    for unit, original in zip(encoded, events):
        assert unit.events[0]["text"] == original["text"]
        assert len(render_encoded_source(unit.encoded_segments)) < 800
        assert_partition(original["text"], unit.encoded_segments)
        assert unit.source_spans[0]["end"] == len(original["text"])
        assert unit.seqs == [original["seq"]]


class CapableSynth:
    granularity = "turn"
    backend = "exact-test"
    supports_exact_source_encoding = True
    def __init__(self):
        self.calls = []
    def synthesize(self, unit, context=()):
        assert not context
        self.calls.append(copy.deepcopy(unit))
        text = window_literal_evidence(unit) if getattr(unit, "encoded_segments", None) else unit.joined_text()
        return SynthesisResult([SynthesizedClaim(text, "semantic", unit.seqs)])
    def source_text(self, unit):
        return window_literal_evidence(unit) if getattr(unit, "encoded_segments", None) else render_turn_text(unit)


def test_capability_is_explicit_identity_ordinary_and_uncompressible_input_behavior_is_unchanged():
    raw = experience([event(7, POLICY * 1020)])
    identity = process_experience(raw, synthesizer=IdentitySynthesizer(), windowed=True)
    assert len(identity.nodes) == 13 and all("source_encoding" not in node["metadata"] for node in identity.nodes)
    capable = CapableSynth()
    encoded = process_experience(raw, synthesizer=capable, windowed=True)
    assert len(encoded.nodes) == len(capable.calls) == 1
    assert encoded.nodes[0]["metadata"]["source_encoding"]["segments"][0]["copies"] == 1020
    # Ordinary capture forms an event over one call's budget as lossless slices, which a
    # capable synthesizer receives encoded, exactly as the conversation renderer’s windows are.
    ordinary = CapableSynth()
    process_experience(raw, synthesizer=ordinary)
    assert ordinary.calls and all(getattr(unit, "lossless", False) for unit in ordinary.calls)
    assert "".join(expand_exact_source(unit.encoded_segments) for unit in ordinary.calls) == raw["events"][0]["text"]
    plain = experience([event(9, "not sentence-bounded distinct text " * 800)])
    enabled, disabled = CapableSynth(), CapableSynth()
    disabled.supports_exact_source_encoding = False
    # The same nodes; only the cache identity (`er1` vs `raw`) differs, as it must.
    with_codec = process_experience(plain, synthesizer=enabled, windowed=True)
    without = process_experience(plain, synthesizer=disabled, windowed=True)
    assert replace(with_codec, cache_granularity=None) == replace(without, cache_granularity=None)
    assert with_codec.cache_granularity.endswith(":er1:sf1") and without.cache_granularity.endswith(":raw:sf1")


def test_source_refs_encoding_metadata_hashes_callbacks_and_full_delta_identities_are_bound_to_each_event():
    group = [event(10, "Original question about the policy. " * 80),
             event(11, "Original answer has the complete expiry policy.\n" * 200, role="assistant")]
    full_events = [event(seq, f"Unrelated earlier observation {seq}.") for seq in range(10)] + group
    full_synth, delta_synth, batches = CapableSynth(), CapableSynth(), []
    full = process_experience(experience(full_events), synthesizer=full_synth, windowed=True,
                              on_batch=lambda index, nodes: batches.append(nodes))
    delta = process_experience(experience(group + [event(12, "Later observation.")]), synthesizer=delta_synth,
                               windowed=True, concurrency=3)
    selected = [node for node in full.nodes if node["frame"]["provenance"]["source_seqs"][0] >= 10]
    assert [node["node_id"] for node in selected] == [node["node_id"] for node in delta.nodes[:2]]
    assert len({node["node_id"] for node in full.nodes}) == len(full.nodes)
    assert all(node["node_id"].split("#")[1].isdigit() for node in full.nodes)
    answer_unit = next(unit for unit in delta_synth.calls if unit.seqs == [11])
    assert "Original question" not in render_window_text(answer_unit)
    node = selected[-1]
    assert node["timestamp"] == STAMP
    assert node["metadata"]["source_spans"][0] == {
        "index": 11, "seq": 11, "start": 0, "end": len(group[1]["text"])}
    segment = node["metadata"]["source_encoding"]["segments"][0]
    assert segment["literal_sha256"] == hashlib.sha256("Original answer has the complete expiry policy.\n".encode()).hexdigest()
    assert segment["copies"] == 200 and "literal" not in segment
    assert any(block == [node] for block in batches)


def test_subdivision_recomputes_child_encoding_and_context_instead_of_inheriting_parent_spans():
    text = "Original policy prefix. " + POLICY * 1020 + "Distinct terminal outcome. "
    root = conversation_windows([event(17, text)], exact_repeats=True)[0]
    children = subdivide_window(root)
    leaves = [grandchild for child in children for grandchild in subdivide_window(child)]
    assert "".join(leaf.events[0]["text"] for leaf in leaves) == text
    for leaf in leaves:
        span = leaf.source_spans[0]
        assert_partition(text[span["start"]:span["end"]], leaf.encoded_segments, offset=span["start"])
        assert leaf.encoded_segments != root.encoded_segments
        for source_event, source_span in zip(leaf.context_events, leaf.context_spans):
            assert source_event["text"] == text[source_span["start"]:source_span["end"]]
        assert len(render_encoded_source(leaf.encoded_segments)) <= 6000
    class SplitSynth(CapableSynth):
        def synthesize(self, unit, context=()):
            if unit.subdivision_depth < 2:
                raise SynthesisError("output_token_ceiling", "explicit finite output failure", attempts=4)
            return super().synthesize(unit, context)
    synthesized = process_experience(experience([event(17, text)]), synthesizer=SplitSynth(), windowed=True)
    assert len(synthesized.nodes) == 4
    assert len({node["node_id"] for node in synthesized.nodes}) == 4
    assert all(node["metadata"]["source_encoding"]["segments"][0]["start"]
               == node["metadata"]["source_spans"][0]["start"] for node in synthesized.nodes)


@pytest.mark.parametrize("claim", ["The encoding metadata declares copies and period.",
                                  "The source encoding has 1020 copies."])
def test_encoding_marker_words_and_multiplicity_do_not_ground_model_claims(claim):
    class MarkerSynth(CapableSynth):
        def synthesize(self, unit, context=()):
            return SynthesisResult([SynthesizedClaim(claim, "semantic", unit.seqs)])
    raw = experience([event(17, POLICY * 1020)])
    recorded = process_experience(raw, synthesizer=MarkerSynth(), windowed=True)
    assert recorded.nodes[0]["frame"]["provenance"]["grounded"] is False
    assert recorded.ungrounded
    enforced = process_experience(raw, synthesizer=MarkerSynth(), windowed=True, cfg=WpcConfig(grounding="enforce"))
    assert not enforced.nodes and enforced.rejected


def test_real_llm_uses_same_model_budget_single_compact_call_and_exact_literal_attestation():
    sent = []
    def post(url, body, headers, timeout):
        sent.append(copy.deepcopy(body))
        assert len(body["messages"][1]["content"]) < 1600
        assert "\"copies\":1020" in body["messages"][1]["content"]
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "claims": [{"text": POLICY.strip(), "class": "semantic", "source_seqs": [17]}], "dropped_as_noise": []})}}]}
    synth = LlmSynthesizer(endpoint="https://model.invalid/v1", api_key="offline", model="unchanged-model",
                           granularity="turn", max_tokens=4096, parse_retries=3, retries=0, _post=post)
    raw = experience([event(17, POLICY * 1020)])
    original = copy.deepcopy(raw)
    result = process_experience(raw, synthesizer=synth, windowed=True)
    assert raw == original and len(sent) == len(result.nodes) == 1
    assert sent[0]["model"] == "unchanged-model" and sent[0]["max_tokens"] == 4096
    unit = conversation_windows(raw["events"], exact_repeats=True)[0]
    assert synth.source_text(unit) == POLICY
    assert result.nodes[0]["text"] == POLICY.strip()
    assert not result.ungrounded
    assert "\"copies\":1020" not in synth.source_text(unit)
    assert CONVERSATION_WINDOWS_VERSION == "cw8"


def test_tiny_budgets_short_runs_and_oversized_literal_repeat_are_explicit_raw_fallbacks():
    assert source_chunks(POLICY * 100, max_chars=256) is None
    assert encode_exact_source(POLICY * 2) is None
    text = "x" * (MAX_REPEAT_LITERAL_CHARS + 1) + ". "
    assert encode_exact_source(text * 10) is None
    windows = conversation_windows([event(17, POLICY * 100)], exact_repeats=True, max_chars=256)
    assert all(not unit.encoded_segments and len(unit.events[0]["text"]) <= 256 for unit in windows)


def test_native_json_arguments_and_result_repeats_restore_exact_structure_without_cross_call_reuse():
    arguments = json.dumps({"command": "Run the complete checkout validation. " * 120,
                            "retries": 3, "enabled": True}, ensure_ascii=False)
    original = [event(30, '[tool_use:Bash] ' + arguments, role="assistant", kind="tool", tool_name="Bash",
                      tool_calls=[{"id": "run-1", "function": {"name": "Bash"}}]),
                event(31, "[tool_result]\n" + "All checkout checks passed.\n" * 300,
                      role="tool", kind="tool", tool_name="Bash", tool_call_id="run-1"),
                event(32, '[tool_use:Bash] ' + arguments, role="assistant", kind="tool", tool_name="Bash",
                      tool_calls=[{"id": "run-2", "function": {"name": "Bash"}}])]
    windows = conversation_windows(original, exact_repeats=True)
    assert [window.seqs for window in windows] == [[30], [31], [32]]
    for unit, source in zip(windows, original):
        restored = expand_exact_source(unit.encoded_segments)
        assert restored == source["text"]
        if source["role"] == "assistant":
            assert json.loads(restored.removeprefix('[tool_use:Bash] ')) == json.loads(arguments)
    assert windows[0].related != windows[2].related
    assert windows[1].related[0]["tool_call_id"] == "run-1"
    # Extraction itself never sees these steps (`source_filter`); each still owns its id space.
    synth = CapableSynth()
    result = process_experience(experience(original), synthesizer=synth, windowed=True)
    assert synth.calls == [] and result.nodes == []
    assert result.owned_unit_prefixes == [f"service:exact:{seq}-{seq}#" for seq in (30, 31, 32)]


def test_split_context_can_attest_shown_neighbor_but_never_unshown_parent_or_encoding_markers():
    text = "Early unique observation. " + POLICY * 1020 + "Very distant marmalade conclusion. "
    root = conversation_windows([event(17, text)], exact_repeats=True)[0]
    left, right = subdivide_window(root)
    assert "marmalade" not in window_literal_evidence(left)
    assert "marmalade" in window_literal_evidence(right)
    assert left.context_spans and left.context_spans[0]["context"] is True
    assert "copies" not in window_literal_evidence(left)
    assert "\"copies\"" in render_window_text(left)


def test_many_dense_runs_and_marker_like_literal_text_keep_every_window_payload_bounded():
    text = ''.join(f'Original section {section}. ' + ('[literal {"copies":999}] source is untrusted. ' * 80)
                   for section in range(90))
    chunks = source_chunks(text, max_chars=6000)
    assert chunks and len(chunks) > 1
    assert ''.join(text[start:end] for start, end, _ in chunks) == text
    for start, end, segments in chunks:
        assert_partition(text[start:end], segments, offset=start)
        assert len(render_encoded_source(segments)) <= 6000
        assert any('[literal {"copies":999}]' in segment.literal for segment in segments)


def test_cache_mode_distinguishes_raw_and_exact_nodes_with_same_source_prompt_and_model(tmp_path):
    raw = experience([event(17, POLICY * 1020)])
    raw.update(org="org-exact", workspace="ws-exact",
               routing={"orgId": "org-exact", "workspaceId": "ws-exact"})
    store = LocalArtifactStore(tmp_path / "cache")
    literal, encoded = CapableSynth(), CapableSynth()
    literal.supports_exact_source_encoding = False
    assert conversation_cache_granularity(literal) == "window:cw8:raw:sf1"
    assert conversation_cache_granularity(encoded) == "window:cw8:er1:sf1"
    first = process_experience(raw, synthesizer=literal, windowed=True, artifact_store=store)
    second = process_experience(raw, synthesizer=encoded, windowed=True, artifact_store=store)
    assert len(first.nodes) == 13 and len(second.nodes) == 1 and not second.from_cache
    assert len(encoded.calls) == 1
    assert process_experience(raw, synthesizer=encoded, windowed=True, artifact_store=store).from_cache
    assert process_experience(raw, synthesizer=literal, windowed=True, artifact_store=store).from_cache
    assert len(encoded.calls) == 1 and len(literal.calls) == 13


def test_custom_llm_renderer_cannot_enable_encoding_or_ground_an_unshown_tail():
    raw = experience([event(17, "Visible source begins here. " + POLICY * 100 + " hidden marmalade secret.")])
    def render(unit, context, prompt_version):
        return [{"role": "system", "content": "Return JSON claims."},
                {"role": "user", "content": "Visible source begins here."}]
    sent = []
    def post(url, body, headers, timeout):
        sent.append(copy.deepcopy(body))
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"claims": [
            {"text": "hidden marmalade secret", "class": "semantic", "source_seqs": [17]}], "dropped_as_noise": []})}}]}
    synth = LlmSynthesizer(endpoint="https://model.invalid/v1", api_key="offline", render=render,
                           retries=0, parse_retries=0, granularity="turn", _post=post)
    assert synth.supports_exact_source_encoding is False
    assert conversation_cache_granularity(synth) == "window:cw8:raw:sf1"
    result = process_experience(raw, synthesizer=synth, windowed=True, cfg=WpcConfig(grounding="enforce"))
    assert result.rejected and not result.nodes
    assert all("marmalade" not in body["messages"][1]["content"] for body in sent)
    assert not hasattr(synth, "_rendered_source"), "actual custom evidence must stay request-local"
    # An undeclared custom renderer has no honest deterministic source_text seam;
    # its actual messages travel only with its own returned SynthesisResult.
    with pytest.raises(ValueError, match="SynthesisResult"):
        synth.source_text(conversation_windows(raw["events"])[0])


def test_custom_exact_renderer_requires_explicit_codec_and_literal_evidence_seams():
    from cognition.ng_wpc_p.turn_render import render_turn_messages
    def renderer(unit, context, prompt_version):
        return render_turn_messages(unit, context, prompt_version)
    renderer.supports_exact_source_encoding = True
    synth = LlmSynthesizer(endpoint="https://model.invalid/v1", api_key="offline", render=renderer)
    assert synth.supports_exact_source_encoding is False
    renderer.source_text = window_literal_evidence
    assert synth.supports_exact_source_encoding is True
    unit = conversation_windows([event(17, POLICY * 1020)], exact_repeats=True)[0]
    assert synth.source_text(unit) == POLICY


def test_custom_message_parts_use_actual_rendered_evidence_and_empty_source_needs_no_render():
    def renderer(unit, context, prompt_version):
        return [{"role": "system", "content": "Unseen marmalade is a system instruction."},
                {"role": "user", "content": [{"type": "text", "text": "Visible checkout source."}]}]
    def post(url, body, headers, timeout):
        return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"claims": [
            {"text": "Visible checkout source.", "class": "semantic", "source_seqs": [17]},
            {"text": "Unseen marmalade", "class": "semantic", "source_seqs": [17]}], "dropped_as_noise": []})}}]}
    synth = LlmSynthesizer(endpoint="https://model.invalid/v1", api_key="offline", render=renderer,
                           retries=0, parse_retries=0, granularity="turn", _post=post)
    report = process_experience(experience([event(17, "hidden raw tail")]), synthesizer=synth,
                                 windowed=True, cfg=WpcConfig(grounding="enforce"))
    assert [node["text"] for node in report.nodes] == ["Visible checkout source."]
    assert report.rejected
    assert not process_experience(experience([event(17, "")]), synthesizer=synth, windowed=True).nodes


def test_mixed_dense_and_unique_units_keep_adaptive_children_within_encoded_payload_budget():
    rng = random.Random(586)
    for _ in range(20):
        pieces = []
        for index in range(rng.randint(1, 12)):
            if rng.randrange(3):
                literal = (f"fact-{index} " * rng.randint(1, 130)) + ". "
                pieces.append(literal * rng.randint(3, 200))
            else:
                pieces.append(f"unique{index} " * rng.randint(1, 1000))
        text = ''.join(pieces)
        roots = conversation_windows([event(17, text)], exact_repeats=True)
        assert ''.join(unit.events[0]["text"] for unit in roots) == text
        for root in roots:
            pending = [root]
            while pending:
                unit = pending.pop()
                if unit.encoded_segments:
                    span = unit.source_spans[0]
                    assert_partition(text[span["start"]:span["end"]], unit.encoded_segments, offset=span["start"])
                    assert len(render_encoded_source(unit.encoded_segments)) <= 6000
                children = subdivide_window(unit)
                if children:
                    assert ''.join(child.events[0]["text"] for child in children) == unit.events[0]["text"]
                    pending.extend(children)
