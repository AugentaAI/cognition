"""The process-wide prose request cap and the prose model default.

Concurrent passes share a limit on total requests in flight. Engram prose uses a
different default model than other callers. All HTTP responses are stubbed."""
import threading
import time

import pytest

from cognition.ng_engine import llm
from cognition.ng_engine.application import run_job
from cognition.ng_engine.llm import (DEFAULT_MODEL, DEFAULT_PROSE_MODEL, LlmSummarizer, build_llm,
                                     build_llm_summarizer_from_env)
from cognition.ng_engine.persistence import _node_to_dict
from cognition.ng_engine.synthetic import planted_nodes

CAP = "NEUROGENESIS_LLM_PROSE_MAX_IN_FLIGHT"


@pytest.fixture
def llm_env(monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_API_KEY", "sk-test")
    for name in ("NEUROGENESIS_LLM_ENDPOINT", "NEUROGENESIS_LLM_GATE", "NEUROGENESIS_LLM_TIMEOUT",
                 "NEUROGENESIS_LLM_MODEL", "NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS",
                 "NEUROGENESIS_LLM_PROSE_CONCURRENCY", "NEUROGENESIS_LLM_PROSE_MAX_MEMBERS",
                 "NEUROGENESIS_LLM_RETRIES", CAP):
        monkeypatch.delenv(name, raising=False)
    # Slots are per process; each test starts from none.
    monkeypatch.setattr(llm, "_PROCESS_SLOTS", None)


class _HeldProvider:
    """A stub provider that answers only once `release` is set. `reached(n)` waits, with no fixed
    sleep, until `n` requests are on the wire at once; `peak` is the most there ever were."""

    def __init__(self, monkeypatch):
        self._live, self.peak = 0, 0
        self._changed = threading.Condition()
        self.release = threading.Event()
        monkeypatch.setattr(llm, "_http_post_json", self._post)

    def _post(self, url, body, headers, timeout):
        with self._changed:
            self._live += 1
            self.peak = max(self.peak, self._live)
            self._changed.notify_all()
        self.release.wait(5)
        with self._changed:
            self._live -= 1
        return {"choices": [{"message": {"content": "A summary."}, "finish_reason": "stop"}]}

    def reached(self, n: int) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: self._live >= n, timeout=5)


def _capped(**kw):
    """A generator as engram prose builds it: capped by the process's slots."""
    return build_llm(process_cap=True, **kw)


# ── the prose model ─────────────────────────────────────────────────────────────────────────────

def test_unset_engram_prose_asks_scaledown_with_s1_and_other_callers_keep_nemotron(llm_env):
    assert DEFAULT_PROSE_MODEL == "scaledown/summarize"
    summ = build_llm_summarizer_from_env()
    assert summ.prompt_version == "s1"
    assert summ.generate.identity == {"model": DEFAULT_PROSE_MODEL, "reasoning_effort": "omit"}
    assert build_llm().identity["model"] == DEFAULT_MODEL == "nvidia/nemotron-3.5-lightning"


def test_a_named_model_still_wins(llm_env, monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_MODEL", DEFAULT_MODEL)
    summ = build_llm_summarizer_from_env()
    assert summ.generate.identity["model"] == DEFAULT_MODEL and summ.prompt_version == "v4"


def test_a_blank_model_is_the_prose_default(llm_env, monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_MODEL", "  ")
    assert build_llm_summarizer_from_env().generate.identity["model"] == DEFAULT_PROSE_MODEL


# ── the process-wide cap ────────────────────────────────────────────────────────────────────────

def test_unset_means_no_process_cap(llm_env):
    assert llm._process_slots() is None


@pytest.mark.parametrize("raw", ["0", "-1", "eight", "2.5"])
def test_an_unreadable_cap_is_one_slot_never_none(llm_env, monkeypatch, capsys, raw):
    monkeypatch.setenv(CAP, raw)
    slots = llm._process_slots()
    assert slots is not None and slots.acquire(blocking=False) and not slots.acquire(blocking=False)
    assert CAP in capsys.readouterr().err


def test_the_cap_bounds_every_pass_in_the_process(llm_env, monkeypatch):
    monkeypatch.setenv(CAP, "2")
    provider = _HeldProvider(monkeypatch)
    # Two passes (two generators, as two concurrent folds build), three requests each.
    passes = [_capped(budget_seconds=10), _capped(budget_seconds=10)]
    answers = []
    threads = [threading.Thread(target=lambda g=g: answers.append(g("p")))
               for g in passes for _ in range(3)]
    for t in threads:
        t.start()
    assert provider.reached(2)
    provider.release.set()
    for t in threads:
        t.join(5)
    assert answers == ["A summary."] * 6 and provider.peak == 2


def test_only_engram_prose_is_capped(llm_env, monkeypatch):
    """Any other `build_llm` caller is neither throttled by the prose cap nor left waiting on it
    with no deadline."""
    monkeypatch.setenv(CAP, "1")
    provider = _HeldProvider(monkeypatch)
    uncapped = [threading.Thread(target=build_llm(), args=("p",)) for _ in range(3)]
    for t in uncapped:
        t.start()
    assert provider.reached(3)
    provider.release.set()
    for t in uncapped:
        t.join(5)


def test_an_unreadable_cap_warns_once_per_setting(llm_env, monkeypatch, capsys):
    monkeypatch.setenv(CAP, "eight")
    first, again = llm._process_slots(), llm._process_slots()
    assert first is again
    assert capsys.readouterr().err.count(CAP) == 1


def test_a_retry_waits_out_its_backoff_without_holding_a_slot(llm_env, monkeypatch):
    """A throttled request sleeping through its backoff or Retry-After is not in flight, so it
    must not hold one of the process's slots while other folds wait for them."""
    monkeypatch.setenv(CAP, "1")
    posts, free_between = [], []

    def fake_post(url, body, headers, timeout):
        posts.append(body)
        if len(posts) == 1:
            raise RuntimeError("throttled")
        return {"choices": [{"message": {"content": "A summary."}, "finish_reason": "stop"}]}

    def fake_retrying(call, **_):
        try:
            call()
        except RuntimeError:
            slots = llm._process_slots()
            free_between.append(slots.acquire(blocking=False))
            slots.release()
        return call()
    monkeypatch.setattr(llm, "_http_post_json", fake_post)
    monkeypatch.setattr(llm, "retrying", fake_retrying)
    assert _capped(budget_seconds=10)("p") == "A summary."
    assert free_between == [True] and len(posts) == 2


def test_a_request_that_never_gets_a_slot_keeps_extractive_prose(llm_env, monkeypatch):
    monkeypatch.setenv(CAP, "1")
    provider = _HeldProvider(monkeypatch)
    holder = threading.Thread(target=_capped(budget_seconds=10), args=("first",))
    holder.start()
    assert provider.reached(1)
    codes = []
    waiting = _capped(budget_seconds=0.2, on_failure=codes.append)
    started = time.monotonic()
    assert waiting("second") == ""
    assert time.monotonic() - started < 2, "waited past its pass's budget"
    assert codes == ["timeout"]
    provider.release.set()
    holder.join(5)
    assert provider.peak == 1


# ── reuse by member set ─────────────────────────────────────────────────────────────────────────

def _job():
    nodes = planted_nodes(n_membranes=4, per_membrane=8, dim=24, spread=0.18, seed=11)[0]
    rows = [{**_node_to_dict(x), "embedding": [float(v) for v in x.embedding]} for x in nodes]
    return {"prev_snapshot": None, "exp_nodes": rows, "activations": [],
            "t_now": max(x.timestamp for x in nodes).isoformat()}


def test_an_unchanged_member_set_reuses_its_summary_when_the_key_moved(monkeypatch):
    """The key also hashes status, core and contradiction, which move between passes while the
    members stand still; `prose_members` keeps such an engram's summary with no request."""
    calls = []

    def generate(prompt):
        calls.append(prompt)
        return '{"insight": "The engram records one practice.", "confidence": "high"}'
    summ = LlmSummarizer(generate=generate)
    monkeypatch.setattr("cognition.ng_engine.llm.build_llm_summarizer_from_env", lambda **_: summ)
    first = run_job({**_job(), "prose_mode": "deferred"})
    engram = sorted(first["engrams"], key=lambda e: e["engram_id"])[0]
    members = {frozenset(engram["member_ids"]): "A summary written earlier."}
    # A cache under a key nothing matches: only the member set can find the summary.
    deferred = run_job({**_job(), "prose_mode": "deferred", "prose_cache": {"0" * 64: "stale"},
                        "prose_members": members})
    assert calls == [] and deferred["prose"]["cached"] == 1
    by_id = {e["engram_id"]: e for e in deferred["engrams"]}
    assert by_id[engram["engram_id"]]["summary"] == "A summary written earlier."
    assert by_id[engram["engram_id"]]["prose_source"] == "llm"
    # It keeps its new key, so the next pass finds it by key.
    assert by_id[engram["engram_id"]]["prose_key"] == engram["prose_key"]
    assert deferred["prose"]["requested"] == len(by_id) - 1
