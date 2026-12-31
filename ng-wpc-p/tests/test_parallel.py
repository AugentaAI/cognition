from contextvars import ContextVar
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from cognition.ng_wpc_p.artifacts import LocalArtifactStore
from cognition.ng_wpc_p.core import process_experience
from cognition.ng_wpc_p.parallel import ordered_parallel
from cognition.ng_wpc_p.synthesizer import IdentitySynthesizer


def experience():
    # Routed, because the claims cache names every artifact under the Workspace its routing
    # gives; an experience without one is processed uncached.
    return {"src": "claude-code", "sid": "parallel", "receivedAt": "2026-10-13T00:00:00Z",
            "routing": {"orgId": "org-1", "workspaceId": "ws-1"},
            "events": [{"seq": i, "role": "user" if i % 2 else "assistant", "kind": "msg",
                        "text": f"The librarian catalogs book {i} after checking the title."}
                       for i in range(1, 7)]}


@pytest.mark.parametrize("items", [[], ["one"]])
def test_serial_work_needs_no_worker_pool(monkeypatch, items):
    def unexpected_pool(*args, **kwargs):
        raise AssertionError("a single unit must not create a worker pool")

    monkeypatch.setattr("cognition.ng_wpc_p.parallel.ThreadPoolExecutor", unexpected_pool)
    assert ordered_parallel(lambda item, index: item, items, 16) == items


def test_sixteen_calls_run_only_when_enough_work_is_available():
    ready, release = threading.Event(), threading.Event()
    lock = threading.Lock()
    calls, results, errors = [], [], []

    def work(item, index):
        with lock:
            calls.append(index)
            if len(calls) == 16:
                ready.set()
        assert release.wait(5)
        return item

    def run():
        try:
            results.extend(ordered_parallel(work, list(range(20)), 16))
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert ready.wait(5), "sixteen independent calls must overlap"
        with lock:
            assert sorted(calls) == list(range(16)), "excess work must wait"
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and not errors
    assert results == list(range(20))


def test_parallel_units_preserve_order_context_and_cache(tmp_path):
    local = ContextVar("trace", default="missing")
    token = local.set("parent-trace")
    second_done = threading.Event()
    contexts = {}

    class Synth(IdentitySynthesizer):
        def synthesize(self, unit, context=()):
            assert local.get() == "parent-trace"
            contexts[unit.min_seq] = list(context)
            if unit.min_seq == 1:
                assert second_done.wait(5), "the second unit must run beside the first"
            result = super().synthesize(unit, context)
            if unit.min_seq == 2:
                second_done.set()
            return result

    try:
        serial = process_experience(experience(), synthesizer=IdentitySynthesizer())
        cache = LocalArtifactStore(tmp_path)
        parallel = process_experience(experience(), synthesizer=Synth(), concurrency=2,
                                      artifact_store=cache)
        assert parallel == serial
        assert contexts[1] and contexts[2] and contexts[1] != contexts[2]
        replay = process_experience(experience(), synthesizer=Synth(), concurrency=4,
                                    artifact_store=cache)
        assert replay.from_cache and replay.nodes == serial.nodes
    finally:
        local.reset(token)


@pytest.mark.parametrize("shared", [False, True])
def test_failure_stops_submission_and_drains_in_flight_work(shared):
    started = threading.Barrier(2)
    failed = threading.Event()
    finished = threading.Event()
    calls = []

    def run(item, index):
        calls.append(index)
        started.wait(5)
        if index == 0:
            failed.set()
            raise RuntimeError("provider unavailable")
        assert failed.wait(5)
        finished.set()
        return item

    with ThreadPoolExecutor(max_workers=2) as executor:
        with pytest.raises(RuntimeError, match="provider unavailable"):
            ordered_parallel(run, list(range(100)), 2, executor=executor if shared else None)
        assert finished.is_set() and sorted(calls) == [0, 1]
        # Caller-owned executors remain usable after a child invocation fails.
        assert executor.submit(lambda: "alive").result() == "alive"
    assert finished.is_set() and sorted(calls) == [0, 1]


def test_a_failed_unit_never_publishes_a_partial_experience_cache(tmp_path):
    class Fails(IdentitySynthesizer):
        def synthesize(self, unit, context=()):
            if unit.min_seq == 2:
                raise RuntimeError("provider unavailable")
            return super().synthesize(unit, context)

    cache = LocalArtifactStore(tmp_path)
    with pytest.raises(RuntimeError, match="provider unavailable"):
        process_experience(experience(), synthesizer=Fails(), concurrency=2, artifact_store=cache)
    recovered = process_experience(experience(), synthesizer=IdentitySynthesizer(),
                                   concurrency=2, artifact_store=cache)
    assert not recovered.from_cache and recovered.nodes
