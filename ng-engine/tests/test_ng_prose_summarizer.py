"""Test the plain-text summarization prompt with a stubbed HTTP transport.

A summarization model receives a system message and member claims. The
response contains the prose directly, without a JSON envelope."""
from __future__ import annotations

import hashlib

import pytest

from cognition.ng_engine import llm
from cognition.ng_engine.llm import (PROSE_MAX_CHARS, LlmSummarizer, _end_at_sentence,
                                     build_llm, build_llm_summarizer_from_env, prose_version_for)
from cognition.ng_engine.prose_prompts import PROSE_S1, get_prose_prompt

MODEL = "scaledown/summarize"


class _Obs:
    def __init__(self, oid, text, ts=""):
        self.observation_id = oid
        self.text = text
        self.timestamp = ts
        self.metadata = {"class": "episodic", "tools": ["Bash"]}


class _Cluster:
    def __init__(self, member_ids, core_id=""):
        self.member_ids = member_ids
        self.core_id = core_id


@pytest.fixture
def summarizer_env(monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("NEUROGENESIS_LLM_MODEL", MODEL)
    for var in ("NEUROGENESIS_LLM_ENDPOINT", "NEUROGENESIS_LLM_REASONING_EFFORT",
                "NEUROGENESIS_LLM_TIMEOUT", "NEUROGENESIS_LLM_MAX_TOKENS",
                "NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS", "NEUROGENESIS_LLM_GATE",
                "NEUROGENESIS_LLM_PROSE_MAX_MEMBERS", "NEUROGENESIS_LLM_PROSE_CONCURRENCY"):
        monkeypatch.delenv(var, raising=False)


def _capture_post(monkeypatch, content):
    calls = []

    def fake_post(url, body, headers, timeout):
        calls.append(body)
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}

    monkeypatch.setattr(llm, "_http_post_json", fake_post)
    return calls


def _members():
    return {"a": _Obs("a", "The agent fixed the stale lock in the demo project.", "2026-10-02T10:00Z"),
            "b": _Obs("b", "The Build docs workflow failed on main.", "2026-10-01T09:00Z"),
            "core": _Obs("core", "The user asked the agent to fix Build docs.", "2026-10-03T08:00Z")}


# ── which prompt a model gets ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model, version", [
    ("scaledown/summarize", "s1"), ("ScaleDown/Summarize", "s1"),
    ("nvidia/nemotron-3.5-lightning", "v4"), ("scaledown/extract", "v4"), (None, "v4")])
def test_the_model_picks_the_prompt(model, version):
    assert prose_version_for(model) == version


def test_the_engram_layer_asks_a_summarizer_with_s1(summarizer_env):
    summ = build_llm_summarizer_from_env()
    assert summ is not None and summ.prompt_version == "s1"


def test_a_chat_model_keeps_v4(summarizer_env, monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_MODEL", "nvidia/nemotron-3.5-lightning")
    assert build_llm_summarizer_from_env().prompt_version == "v4"


def test_an_unset_model_is_the_summarizer(summarizer_env, monkeypatch):
    """engram prose asks ScaleDown unless a model is named."""
    monkeypatch.delenv("NEUROGENESIS_LLM_MODEL")
    assert build_llm_summarizer_from_env().prompt_version == "s1"


def test_s1_prompt_matches_its_version():
    """Changing the prompt text requires a distinct cache version."""
    assert get_prose_prompt("s1") == PROSE_S1
    assert hashlib.sha256(PROSE_S1.encode()).hexdigest()[:16] == "6b2559af80f642ad"


# ── the request ─────────────────────────────────────────────────────────────────────────────────

def test_the_request_is_a_system_message_and_the_claims(summarizer_env, monkeypatch):
    calls = _capture_post(monkeypatch, "The user asked the agent to fix the Build docs workflow.")
    summ = build_llm_summarizer_from_env()
    obs = _members()
    summ.summarize(_Cluster(["a", "b", "core"], core_id="core"), obs)
    (body,) = calls
    assert body["model"] == MODEL
    assert body["messages"] == [
        {"role": "system", "content": PROSE_S1},
        # The core first, then chronological -- and the claims alone: no ENGRAM block, no tags.
        {"role": "user", "content": "- The user asked the agent to fix Build docs.\n"
                                    "- The Build docs workflow failed on main.\n"
                                    "- The agent fixed the stale lock in the demo project."}]
    # ScaleDown takes max_tokens alone: no reasoning field, whatever the effort is set to.
    assert "reasoning" not in body and "reasoning_effort" not in body
    assert "response_format" not in body
    assert body["provider"] == {"zdr": True, "data_collection": "deny"}


def test_a_configured_effort_is_not_sent_and_not_keyed(summarizer_env, monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_REASONING_EFFORT", "high")
    calls = _capture_post(monkeypatch, "x")
    gen = build_llm()
    gen([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    assert "reasoning" not in calls[0]
    # The cache key records what the model is asked, and it is asked no effort.
    assert gen.identity == {"model": MODEL, "reasoning_effort": "omit"}


def test_a_string_prompt_is_still_one_user_message(summarizer_env, monkeypatch):
    calls = _capture_post(monkeypatch, "x")
    build_llm()("summarize these")
    assert calls[0]["messages"] == [{"role": "user", "content": "summarize these"}]


def test_the_prose_key_separates_s1_from_v4():
    """A pass that moves from Nemotron (v4) to ScaleDown (s1) asks again; it never serves a summary
    written under the other prompt."""
    obs, cluster = _members(), _Cluster(["a", "b", "core"], core_id="core")

    def gen(prompt):
        return ""
    gen.identity = {"model": MODEL, "reasoning_effort": "omit"}
    s1 = LlmSummarizer(generate=gen, prompt_version="s1").prose_key(cluster, obs)
    v4 = LlmSummarizer(generate=gen, prompt_version="v4").prose_key(cluster, obs)
    assert s1 != v4


# ── the answer ──────────────────────────────────────────────────────────────────────────────────

def _interpret(answer):
    codes = []
    summ = LlmSummarizer(generate=lambda p: "", prompt_version="s1", on_failure=codes.append)
    return summ.interpret(answer, ["note"]), codes


def test_a_plain_answer_is_the_memory():
    mem, codes = _interpret("  The Build docs workflow failed on main because the lock was stale;\n"
                            "the agent updated the lock and the workflow passed.  ")
    assert mem.summary == ("The Build docs workflow failed on main because the lock was stale; "
                           "the agent updated the lock and the workflow passed.")
    assert mem.confidence == ""            # not asked for, and none is invented
    assert codes == []


def test_an_envelope_answer_keeps_its_insight():
    mem, _ = _interpret('{"insight": "The agent fixed the stale lock in the demo project.", "confidence": "high"}')
    assert mem.summary == "The agent fixed the stale lock in the demo project."


@pytest.mark.parametrize("reply", [
    "Here is the consolidated memory:", "I'm sorry, I cannot summarize these notes.",
    "{", "```json", "Notes", "<think>"])
def test_a_non_statement_is_refused(reply):
    mem, codes = _interpret(reply)
    assert mem.summary == ""
    assert codes == ["validation_rejected"]


def test_a_long_memory_ends_at_a_sentence_not_mid_word():
    sentence = "The agent measured the fold on a test corpus and recorded every pass in the ledger. "
    mem, _ = _interpret(sentence * 20)
    assert len(mem.summary) <= PROSE_MAX_CHARS
    assert mem.summary.endswith("ledger.")
    assert not mem.summary.endswith("…")


def test_one_run_on_sentence_falls_back_to_the_marked_cut():
    text = "word " * 400
    cut = _end_at_sentence(text)
    assert len(cut) <= PROSE_MAX_CHARS + 2 and cut.endswith("…")


def test_a_sentence_ending_exactly_at_the_limit_is_kept():
    head = "x" * (PROSE_MAX_CHARS - 1) + "."
    assert _end_at_sentence(head + " More text follows here.") == head


def test_a_memory_within_the_limit_is_untouched():
    assert _end_at_sentence("Short. Memory.") == "Short. Memory."
