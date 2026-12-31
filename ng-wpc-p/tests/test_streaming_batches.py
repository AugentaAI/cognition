"""Validated provisional output before completion, with unchanged terminal results."""
import threading
from contextlib import contextmanager

import pytest

from cognition.ng_wpc_p import (IdentitySynthesizer, SynthesisCancelled, WpcConfig,
                               process_experience)
from cognition.ng_wpc_p.document import DocumentOptions, process_document
from cognition.ng_wpc_p.parallel import ordered_parallel
from cognition.ng_wpc_p.synthesizer import SynthesisResult, SynthesizedClaim


def trajectory():
    return {"src": "service", "sid": "stream", "receivedAt": "2026-10-14T00:00:00Z",
            "events": [{"seq": index, "kind": "msg", "role": "user",
                        "text": "The authentication service checks expiry values in seconds."}
                       for index in range(1, 4)]}


def document():
    return {"src": "service", "sid": "document", "type": "doc",
            "receivedAt": "2026-10-14T00:00:00Z",
            "data": {"text": "\n\n".join([
                "The authentication service compares expiry values expressed in seconds.",
                "The deployment service starts only after all required local checks pass.",
                "The database retains document revision heads after every successful write."])}}


@pytest.mark.parametrize("kind", ["trajectory", "document"])
def test_valid_batch_arrives_while_a_later_model_call_is_blocked_and_final_parity_holds(kind):
    release, observed, later_started = threading.Event(), threading.Event(), threading.Event()
    calls, batches, outputs, errors = [], [], [], []

    class Delayed(IdentitySynthesizer):
        def synthesize(self, unit, context=()):
            if unit.min_seq == 2:
                later_started.set()
                assert release.wait(5), "test must release the slow later call"
            calls.append(unit.min_seq)
            return super().synthesize(unit, context)

    def on_batch(index, nodes):
        assert all(node["frame"]["provenance"]["source_seqs"] for node in nodes)
        batches.append((index, nodes))
        if index == 0:
            assert not release.is_set()
            observed.set()

    def process(synth, hook=None):
        if kind == "trajectory":
            return process_experience(trajectory(), synthesizer=synth, concurrency=2, on_batch=hook)
        return process_document(document(), synthesizer=synth,
                                options=DocumentOptions(chunk_chars=80, concurrency=2), on_batch=hook)

    expected = process(IdentitySynthesizer())

    def run():
        try:
            outputs.append(process(Delayed(), on_batch))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert later_started.wait(5)
        assert observed.wait(5), "an accepted batch must precede whole-experience completion"
        assert not outputs
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and not errors
    assert outputs == [expected]
    assert sorted(index for index, _ in batches) == [0, 1, 2]
    assert sorted(calls) == [1, 2, 3]


def test_callback_cannot_edit_the_authoritative_nodes():
    expected = process_experience(trajectory(), synthesizer=IdentitySynthesizer())

    def mutate(index, nodes):
        for node in nodes:
            node["text"] = "edited by observer"
            node["frame"].clear()
    actual = process_experience(trajectory(), synthesizer=IdentitySynthesizer(), on_batch=mutate)
    assert actual == expected


def test_out_of_order_callbacks_do_not_reorder_final_nodes_or_duplicate_text_warnings():
    seen, first_blocked, later_observed = [], threading.Event(), threading.Event()

    class Reordered(IdentitySynthesizer):
        def synthesize(self, unit, context=()):
            if unit.min_seq == 1:
                first_blocked.set()
                assert later_observed.wait(5)
            return super().synthesize(unit, context)

    def on_batch(index, nodes):
        seen.append(index)
        if index == 1:
            later_observed.set()
    expected = process_experience(trajectory(), synthesizer=IdentitySynthesizer())
    actual = process_experience(trajectory(), synthesizer=Reordered(), concurrency=2, on_batch=on_batch)
    assert first_blocked.is_set() and seen.index(1) < seen.index(0)
    assert actual == expected
    assert [node["frame"]["provenance"]["source_seqs"] for node in actual.nodes] == [[1], [2], [3]]
    assert any("duplicates node" in warning.message for warning in actual.warnings)


def test_rejected_claims_never_enter_a_provisional_batch():
    class Unattested(IdentitySynthesizer):
        def synthesize(self, unit, context=()):
            return SynthesisResult(claims=[SynthesizedClaim(
                "Zorglington secretly transmuted plutonium inside Venus yesterday.",
                "semantic", list(unit.seqs))])
    batches = []
    result = process_experience(trajectory(), synthesizer=Unattested(), cfg=WpcConfig(grounding="enforce"),
                                on_batch=lambda index, nodes: batches.append(nodes))
    assert batches == [[], [], []] and result.nodes == [] and result.rejected


def test_a_later_failure_invalidates_the_operation_without_final_cache_publication(tmp_path):
    from cognition.ng_wpc_p.artifacts import LocalArtifactStore

    class Failed(IdentitySynthesizer):
        def synthesize(self, unit, context=()):
            if unit.min_seq == 2:
                raise RuntimeError("provider unavailable")
            return super().synthesize(unit, context)
    cache, seen = LocalArtifactStore(tmp_path), []
    with pytest.raises(RuntimeError, match="provider unavailable"):
        process_experience(trajectory(), synthesizer=Failed(), artifact_store=cache,
                           on_batch=lambda index, nodes: seen.append(index))
    assert seen == [0]
    assert not process_experience(trajectory(), synthesizer=IdentitySynthesizer(),
                                  artifact_store=cache).from_cache


def test_cancellation_after_first_callback_stops_serial_submissions():
    stopped, calls = threading.Event(), []
    def work(item, index):
        calls.append(index)
        return item
    with pytest.raises(SynthesisCancelled):
        ordered_parallel(work, list(range(100)), 1, cancelled=stopped.is_set,
                         on_result=lambda index, result: stopped.set())
    assert calls == [0]


def test_cancellation_in_the_last_callback_still_refuses_terminal_success():
    stopped = threading.Event()
    with pytest.raises(SynthesisCancelled):
        ordered_parallel(lambda item, index: item, ["only"], 1,
                         cancelled=stopped.is_set, on_result=lambda index, result: stopped.set())


def test_known_duplicate_nodes_do_not_enter_a_second_provisional_batch():
    experience = trajectory()
    experience["events"][1]["seq"] = 1
    batches = []
    with pytest.raises(ValueError, match="duplicate node_id"):
        process_experience(experience, synthesizer=IdentitySynthesizer(),
                           on_batch=lambda index, nodes: batches.append(index))
    assert batches == [0]


def test_callback_backpressure_bounds_future_submission():
    held, release, calls, errors = threading.Event(), threading.Event(), [], []
    def work(item, index):
        calls.append(index)
        return item
    def observe(index, result):
        if not held.is_set():
            held.set()
            assert release.wait(5)
    def run():
        try:
            ordered_parallel(work, list(range(100)), 2, on_result=observe)
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert held.wait(5)
        assert len(calls) <= 2
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and not errors and len(calls) == 100


def test_cancelled_work_waiting_for_shared_limiter_never_calls_model_or_closes_limiter():
    stopped, acquired, release, calls, errors = (threading.Event(), threading.Event(),
                                                threading.Event(), [], [])
    class Limiter:
        @contextmanager
        def model_call(self):
            acquired.set()
            assert release.wait(5)
            yield
    class Synth(IdentitySynthesizer):
        def synthesize(self, unit, context=()):
            calls.append(unit.min_seq)
            return super().synthesize(unit, context)
    limiter = Limiter()
    def run():
        try:
            process_experience(trajectory(), synthesizer=Synth(), concurrency=2,
                               limiter=limiter, cancelled=stopped.is_set)
        except BaseException as exc:
            errors.append(exc)
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert acquired.wait(5)
        stopped.set()
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and len(errors) == 1 and isinstance(errors[0], SynthesisCancelled)
    assert calls == []
    # The same shared limiter remains usable by the next request.
    assert process_experience(trajectory(), synthesizer=Synth(), limiter=limiter).nodes
