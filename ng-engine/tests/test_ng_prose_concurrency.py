"""Bounded concurrent prose: several engram prose requests in flight within one budget.

All offline. `generate_many` is exercised directly with stub generators, and `run_job` through
`build_llm_summarizer_from_env` with the HTTP seam stubbed and the budget clock faked, so the
budget can be spent without waiting for it.
"""
import hashlib
import json
import threading
import time

import pytest

from cognition.ng_engine import llm
from cognition.ng_engine.application import run_job
from cognition.ng_engine.llm import (MAX_PROSE_CONCURRENCY, LlmSummarizer,
                                     build_llm_summarizer_from_env, generate_many)
from cognition.ng_engine.persistence import _node_to_dict
from cognition.ng_engine.synthetic import planted_nodes


# ---------------------------------------------------------------- generate_many

def test_answers_come_back_in_prompt_order_and_requests_start_in_the_given_order():
    started = []
    answers = generate_many(lambda p: started.append(p) or p.upper(), ["a", "b", "c"],
                            order=[2, 0, 1])
    assert started == ["c", "a", "b"]
    assert answers == ["A", "B", "C"]


def test_a_raising_request_answers_empty_and_the_others_still_answer():
    def generate(p):
        if p == "bad":
            raise RuntimeError("provider exploded")
        return f"ok {p}"
    assert generate_many(generate, ["x", "bad", "y", "z"], concurrency=3) == ["ok x", "", "ok y", "ok z"]


def test_slow_requests_overlap_up_to_the_concurrency_and_no_further():
    lock, live, peak = threading.Lock(), [0], [0]

    def generate(p):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.15)
        with lock:
            live[0] -= 1
        return p

    t0 = time.monotonic()
    answers = generate_many(generate, [str(i) for i in range(8)], concurrency=4)
    elapsed = time.monotonic() - t0
    assert answers == [str(i) for i in range(8)]
    assert peak[0] == 4
    assert elapsed < 8 * 0.15 * 0.6, f"8 requests at concurrency 4 took {elapsed:.2f}s"


def test_order_must_be_a_permutation():
    with pytest.raises(ValueError):
        generate_many(lambda p: p, ["a", "b"], order=[0, 0])


# ---------------------------------------------------------------- the environment knob

@pytest.fixture
def llm_env(monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_API_KEY", "sk-test")
    for name in ("NEUROGENESIS_LLM_ENDPOINT", "NEUROGENESIS_LLM_GATE", "NEUROGENESIS_LLM_TIMEOUT",
                 "NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS", "NEUROGENESIS_LLM_PROSE_CONCURRENCY",
                 "NEUROGENESIS_LLM_PROSE_MAX_MEMBERS"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("raw,expected,warns", [
    (None, 1, False), ("", 1, False), ("4", 4, False), ("1", 1, False),
    ("0", 1, True), ("-2", 1, True), ("four", 1, True), ("2.5", 1, True),
    (str(MAX_PROSE_CONCURRENCY + 1), MAX_PROSE_CONCURRENCY, True),
])
def test_the_concurrency_knob(llm_env, monkeypatch, capsys, raw, expected, warns):
    if raw is not None:
        monkeypatch.setenv("NEUROGENESIS_LLM_PROSE_CONCURRENCY", raw)
    assert build_llm_summarizer_from_env().concurrency == expected
    assert ("NEUROGENESIS_LLM_PROSE_CONCURRENCY" in capsys.readouterr().err) is warns


# ---------------------------------------------------------------- through run_job

def _job():
    nodes = planted_nodes(n_membranes=4, per_membrane=8, dim=24, spread=0.18, seed=11)[0]
    rows = [{**_node_to_dict(x), "embedding": [float(v) for v in x.embedding]} for x in nodes]
    return {"prev_snapshot": None, "exp_nodes": rows, "activations": [],
            "t_now": max(x.timestamp for x in nodes).isoformat()}


def _answer(prompt: str) -> str:
    """A deterministic, prompt-specific answer in the v4 envelope."""
    digest = hashlib.sha256(prompt.encode()).hexdigest()[:10]
    return json.dumps({"insight": f"The engram keyed {digest} records one practice.",
                       "confidence": "high"})


def test_concurrency_changes_nothing_but_wall_time(monkeypatch):
    """Answers are applied in engram order on the calling thread, so the result is the same
    object whatever the concurrency -- digest, snapshot and every engram's prose."""
    def run(concurrency):
        def generate(prompt):
            time.sleep(0.02)
            return _answer(prompt)
        summ = LlmSummarizer(generate=generate, concurrency=concurrency)
        monkeypatch.setattr("cognition.ng_engine.llm.build_llm_summarizer_from_env", lambda **_: summ)
        return run_job(_job())
    one, four = run(1), run(4)
    assert len(one["engrams"]) >= 3, "too few engrams for the comparison to mean anything"
    assert all(e["prose_source"] == "llm" for e in one["engrams"])
    assert one["digest"] == four["digest"]
    assert one["engrams"] == four["engrams"]


def test_a_failed_request_leaves_only_its_engram_extractive(monkeypatch):
    calls = []

    def generate(prompt):
        calls.append(prompt)
        if len(calls) == 2:
            raise RuntimeError("one provider error")
        return _answer(prompt)
    summ = LlmSummarizer(generate=generate, concurrency=1)
    monkeypatch.setattr("cognition.ng_engine.llm.build_llm_summarizer_from_env", lambda **_: summ)
    sources = [e["prose_source"] for e in run_job(_job())["engrams"]]
    assert sources.count("extractive") == 1
    assert sources.count("llm") == len(sources) - 1


class _Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def monotonic(self):
        return self.now


def test_a_spent_budget_leaves_the_coldest_engrams_extractive(llm_env, monkeypatch):
    """Requests start hottest first, so when the budget runs out it is the coldest engrams that
    keep their extractive prose. Each stubbed request costs 10 s of a 25 s budget: three answer,
    the rest find the budget spent."""
    clock = _Clock()
    monkeypatch.setattr(llm, "time", clock)
    monkeypatch.setenv("NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS", "25")

    def fake_post(url, body, headers, timeout):
        clock.now += 10
        return {"choices": [{"message": {"content": _answer(body["messages"][0]["content"])}}]}
    monkeypatch.setattr(llm, "_http_post_json", fake_post)

    engrams = run_job(_job())["engrams"]
    heats = [e["heat"] for e in engrams]
    assert len(engrams) >= 4 and len(set(heats)) == len(heats), "needs distinct heats to rank"
    by_heat = sorted(engrams, key=lambda e: -e["heat"])
    assert [e["prose_source"] for e in by_heat] == ["llm"] * 3 + ["extractive"] * (len(engrams) - 3)


# ---------------------------------------------------------------- answers as they arrive

@pytest.mark.parametrize("concurrency", [1, 4])
def test_each_answer_is_reported_once_on_the_calling_thread(concurrency):
    caller = threading.get_ident()
    seen = []

    def on_answer(i, answer):
        seen.append((i, answer, threading.get_ident()))
    answers = generate_many(lambda p: time.sleep(0.01) or p.upper(), ["a", "b", "c", "d"],
                            concurrency=concurrency, order=[3, 1, 0, 2], on_answer=on_answer)
    assert answers == ["A", "B", "C", "D"]
    assert sorted((i, a) for i, a, _ in seen) == [(0, "A"), (1, "B"), (2, "C"), (3, "D")]
    assert {thread for _, _, thread in seen} == {caller}
    if concurrency == 1:
        assert [i for i, _, _ in seen] == [3, 1, 0, 2]


def test_an_answer_is_reported_before_a_slower_one_finishes():
    release = threading.Event()
    reported = []

    def generate(p):
        if p == "slow":
            assert release.wait(5), "the fast answer was never reported"
        return p

    def on_answer(i, answer):
        reported.append(answer)
        if answer == "fast":
            release.set()
    generate_many(generate, ["slow", "fast"], concurrency=2, on_answer=on_answer)
    assert reported == ["fast", "slow"]


def test_a_raising_callback_stops_requests_that_have_not_started():
    started = []

    def generate(p):
        started.append(p)
        time.sleep(0.05)
        return p

    def on_answer(i, answer):
        raise RuntimeError("store down")
    with pytest.raises(RuntimeError):
        generate_many(generate, [str(i) for i in range(12)], concurrency=2, on_answer=on_answer)
    assert len(started) < 12


def test_a_deferred_pass_returns_its_prose_unasked_and_the_same_snapshot(monkeypatch):
    calls = []

    def generate(prompt):
        calls.append(prompt)
        return _answer(prompt)
    summ = LlmSummarizer(generate=generate, concurrency=1)
    monkeypatch.setattr("cognition.ng_engine.llm.build_llm_summarizer_from_env", lambda **_: summ)
    inline = run_job(_job())
    calls.clear()

    deferred = run_job({**_job(), "prose_mode": "deferred"})
    assert calls == [], "a deferred pass sent a prose request before returning"
    assert deferred["digest"] == inline["digest"]
    assert deferred["snapshot_text"] == inline["snapshot_text"]
    assert {e["prose_source"] for e in deferred["engrams"]} == {"pending"}
    assert deferred["prose"] == {"cached": 0, "requested": len(deferred["engrams"])}
    pending = {e["engram_id"]: e for e in deferred["engrams"]}
    assert all(e["prose_key"] for e in pending.values())

    reported = []
    outcome = deferred["prose_work"].run(on_engram=reported.append)
    assert outcome == {"written": len(pending), "extractive": 0, "failures": {}}
    assert len(calls) == len(pending)
    assert sorted(r["engram_id"] for r in reported) == sorted(pending)
    inline_by_id = {e["engram_id"]: e for e in inline["engrams"]}
    for r in reported:
        assert r["prose_source"] == "llm"
        assert r["prose_key"] == pending[r["engram_id"]]["prose_key"]
        assert r["summary"] == inline_by_id[r["engram_id"]]["summary"]


def test_a_deferred_pass_takes_cached_prose_at_once_and_asks_only_the_rest(monkeypatch):
    calls = []

    def generate(prompt):
        calls.append(prompt)
        return _answer(prompt)
    summ = LlmSummarizer(generate=generate, concurrency=1)
    monkeypatch.setattr("cognition.ng_engine.llm.build_llm_summarizer_from_env", lambda **_: summ)
    first = run_job(_job())
    keep = first["engrams"][0]
    calls.clear()

    deferred = run_job({**_job(), "prose_mode": "deferred",
                        "prose_cache": {keep["prose_key"]: keep["summary"]}})
    by_id = {e["engram_id"]: e for e in deferred["engrams"]}
    assert by_id[keep["engram_id"]]["prose_source"] == "llm"
    assert by_id[keep["engram_id"]]["summary"] == keep["summary"]
    assert deferred["prose"] == {"cached": 1, "requested": len(by_id) - 1}
    reported = []
    deferred["prose_work"].run(on_engram=reported.append)
    assert keep["engram_id"] not in {r["engram_id"] for r in reported}
    assert len(reported) == len(calls) == len(by_id) - 1


def test_a_deferred_pass_with_a_failing_store_still_settles_every_engram(monkeypatch, capsys):
    summ = LlmSummarizer(generate=_answer, concurrency=2)
    monkeypatch.setattr("cognition.ng_engine.llm.build_llm_summarizer_from_env", lambda **_: summ)
    deferred = run_job({**_job(), "prose_mode": "deferred"})

    def store(record):
        raise RuntimeError("store down")
    outcome = deferred["prose_work"].run(on_engram=store)
    assert outcome["written"] == len(deferred["engrams"])
    assert "not stored" in capsys.readouterr().err


def test_a_deferred_pass_without_the_prose_layer_owes_nothing(llm_env, monkeypatch):
    monkeypatch.delenv("NEUROGENESIS_LLM_API_KEY")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    deferred = run_job({**_job(), "prose_mode": "deferred"})
    assert deferred["prose_work"] is None and deferred["prose"] is None
    assert {e["prose_source"] for e in deferred["engrams"]} == {""}


def test_an_unknown_prose_mode_is_refused():
    with pytest.raises(ValueError):
        run_job({**_job(), "prose_mode": "later"})
