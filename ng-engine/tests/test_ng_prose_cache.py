"""The prose cache: an engram whose prose inputs did not change keeps its LLM summary.

All offline: the generator is a counting stub. `prose_key` is exercised on a plain cluster, and the
cache end to end through `run_job`.
"""
import hashlib
import json
from types import SimpleNamespace

import pytest

from cognition.ng_engine._kernel.models import Observation
from cognition.ng_engine.application import run_job
from cognition.ng_engine.llm import LlmSummarizer
from cognition.ng_engine.persistence import _node_to_dict
from cognition.ng_engine.synthetic import planted_nodes


def _generate(calls, model="vendor/model-a"):
    def generate(prompt):
        calls.append(prompt)
        digest = hashlib.sha256(prompt.encode()).hexdigest()[:10]
        return json.dumps({"insight": f"The engram keyed {digest} records one practice.",
                           "confidence": "high"})
    generate.identity = {"model": model, "reasoning_effort": "high"}
    return generate


# ---------------------------------------------------------------- the key

def _cluster(**over):
    base = dict(engram_id="e001", member_ids=["n1", "n2", "n3"], core_id="n1",
                memory_class="procedural", status="active", strength=2.5, peak_strength=3.0,
                permeability=0.2, contradiction=False, contradiction_reason="",
                contradiction_split=[], strength_history=[], born_t=None)
    base.update(over)
    return SimpleNamespace(**base)


def _obs(**texts):
    out = {}
    for i, nid in enumerate(("n1", "n2", "n3", "n4")):
        out[nid] = Observation(observation_id=nid, source_user="",
                               text=texts.get(nid, f"claim {nid}"),
                               timestamp=f"2026-10-0{i + 1}T00:00:00+00:00",
                               metadata={"class": "procedural"})
    return out


@pytest.fixture
def summ():
    return LlmSummarizer(generate=_generate([]))


def test_the_key_ignores_what_moves_every_pass(summ):
    key = summ.prose_key(_cluster(), _obs())
    assert key == summ.prose_key(_cluster(strength=9.0, peak_strength=9.5, permeability=0.9,
                                          strength_history=[["2026-10-09T00:00:00Z", 9.0]] * 3),
                                 _obs())
    assert key == summ.prose_key(_cluster(engram_id="e042"), _obs())     # a rebuild re-mints ids
    assert key == summ.prose_key(_cluster(member_ids=["n3", "n1", "n2"]), _obs())


@pytest.mark.parametrize("change", [
    lambda c, o: (_cluster(member_ids=["n1", "n2", "n3", "n4"]), o),     # one new member
    lambda c, o: (c, _obs(n2="claim n2, edited")),                       # a member's text
    lambda c, o: (_cluster(core_id="n2"), o),
    lambda c, o: (_cluster(memory_class="semantic"), o),
    lambda c, o: (_cluster(status="weakened"), o),
    lambda c, o: (_cluster(contradiction=True, contradiction_reason="terminal-state conflict"), o),
])
def test_the_key_moves_with_what_the_summary_is_written_from(summ, change):
    cluster, obs = change(_cluster(), _obs())
    assert summ.prose_key(cluster, obs, cls=cluster.memory_class) != \
        summ.prose_key(_cluster(), _obs(), cls="procedural")


def test_the_key_moves_with_how_the_model_is_asked():
    calls = []
    base = LlmSummarizer(generate=_generate(calls)).prose_key(_cluster(), _obs())
    for other in (LlmSummarizer(generate=_generate(calls, model="vendor/model-b")),
                  LlmSummarizer(generate=_generate(calls), prompt_version="v3"),
                  LlmSummarizer(generate=_generate(calls), max_members=2)):
        assert other.prose_key(_cluster(), _obs()) != base
    assert not calls, "computing a key never calls the model"


def test_the_basis_is_member_content_and_how_the_model_is_asked(summ):
    basis = summ.prose_basis(_cluster(), _obs())
    assert len(basis["members"]) == 3 and basis["members"] == sorted(basis["members"])
    # The engram's own state does not move it, nor do member ids: a re-minted claim says the same.
    assert summ.prose_basis(_cluster(member_ids=["n3", "n1", "n2"], core_id="n2", status="weakened",
                                     memory_class="semantic", contradiction=True), _obs()) == basis
    renamed = {f"x{nid}": o for nid, o in _obs().items()}
    assert summ.prose_basis(_cluster(member_ids=["xn1", "xn2", "xn3"]), renamed) == basis
    # A member's content does.
    edited = summ.prose_basis(_cluster(), _obs(n2="claim n2, edited"))
    assert edited["ask"] == basis["ask"] and len(set(edited["members"]) & set(basis["members"])) == 2
    for other in (LlmSummarizer(generate=_generate([], model="vendor/model-b")),
                  LlmSummarizer(generate=_generate([]), prompt_version="v3")):
        assert other.prose_basis(_cluster(), _obs())["ask"] != basis["ask"]


# ---------------------------------------------------------------- through run_job

def _job(**extra):
    nodes = planted_nodes(n_membranes=4, per_membrane=8, dim=24, spread=0.18, seed=11)[0]
    rows = [{**_node_to_dict(x), "embedding": [float(v) for v in x.embedding]} for x in nodes]
    return {"prev_snapshot": None, "exp_nodes": rows, "activations": [],
            "t_now": max(x.timestamp for x in nodes).isoformat(), **extra}


def _with(monkeypatch, generate):
    summ = LlmSummarizer(generate=generate)
    monkeypatch.setattr("cognition.ng_engine.llm.build_llm_summarizer_from_env", lambda **_: summ)


def _cache_of(result):
    return {e["prose_key"]: e["summary"] for e in result["engrams"] if e["prose_source"] == "llm"}


def test_an_unchanged_pass_asks_the_model_nothing(monkeypatch):
    calls = []
    _with(monkeypatch, _generate(calls))
    first = run_job(_job())
    n = len(first["engrams"])
    assert n >= 3 and len(calls) == n
    assert first["prose"] == {"cached": 0, "requested": n}

    second = run_job(_job(prose_cache=_cache_of(first)))
    assert len(calls) == n, "a cached engram must not reach the model"
    assert second["prose"] == {"cached": n, "requested": 0}
    assert [(e["prose_source"], e["summary"], e["prose_key"]) for e in second["engrams"]] == \
           [(e["prose_source"], e["summary"], e["prose_key"]) for e in first["engrams"]]
    assert second["digest"] == first["digest"]


def test_a_stale_or_malformed_entry_is_a_miss(monkeypatch):
    calls = []
    _with(monkeypatch, _generate(calls))
    first = run_job(_job())
    cache = _cache_of(first)
    stale_key = first["engrams"][0]["prose_key"]
    cache.pop(stale_key)
    cache.update({"not-a-key": "orphan prose", stale_key[::-1]: "x", 7: "bad", "blank": " "})
    calls.clear()
    second = run_job(_job(prose_cache=cache))
    assert second["prose"] == {"cached": len(first["engrams"]) - 1, "requested": 1}
    assert len(calls) == 1


def test_a_different_model_misses_every_entry(monkeypatch):
    calls = []
    _with(monkeypatch, _generate(calls))
    cache = _cache_of(run_job(_job()))
    _with(monkeypatch, _generate(calls, model="vendor/model-b"))
    again = run_job(_job(prose_cache=cache))
    assert again["prose"]["cached"] == 0


def test_the_cache_changes_neither_the_digest_nor_the_snapshot(monkeypatch):
    monkeypatch.delenv("NEUROGENESIS_LLM_API_KEY", raising=False)
    off = run_job(_job())
    assert off["prose"] is None
    assert all("prose_key" not in e for e in off["engrams"])        # only when the layer ran
    _with(monkeypatch, _generate([]))
    on = run_job(_job(prose_cache={"k": "v"}))
    assert on["digest"] == off["digest"] and on["snapshot_text"] == off["snapshot_text"]
    assert "prose_key" not in on["snapshot_text"] and "prose_basis" not in on["snapshot_text"]
    assert all("prose_basis" in e for e in on["engrams"])


# ---------------------------------------------------------------- a minor membership change

def _planted():
    """Three planted membranes whose largest engram has 9 members and survives losing one."""
    nodes = planted_nodes(n_membranes=3, per_membrane=16, dim=24, spread=0.18, seed=11)[0]
    rows = [{**_node_to_dict(x), "embedding": [float(v) for v in x.embedding]} for x in nodes]
    return rows, max(x.timestamp for x in nodes).isoformat()


def _pass(rows, t, gone=(), after=None):
    """One fold of `rows` minus `gone`, offered what `after` served."""
    job = {"prev_snapshot": None, "exp_nodes": [r for r in rows if r["node_id"] not in gone],
           "activations": [], "t_now": t}
    if after is not None:
        job.update(prose_cache=_cache_of(after),
                   prose_basis=[e for e in after["engrams"] if e["prose_source"] == "llm"])
    return run_job(job)


def _holding(result, members):
    """The engram that holds most of `members`."""
    return max(result["engrams"], key=lambda e: len(set(e["member_ids"]) & set(members)))


def test_a_minor_membership_change_keeps_the_summary(monkeypatch):
    calls = []
    _with(monkeypatch, _generate(calls))
    rows, t = _planted()
    first = _pass(rows, t)
    big = max(first["engrams"], key=lambda e: len(e["member_ids"]))
    assert len(big["member_ids"]) == 9
    calls.clear()
    second = _pass(rows, t, gone=big["member_ids"][:1], after=first)       # 8 of 9: 0.89
    assert calls == [] and second["prose"] == {"cached": 3, "requested": 0}
    kept = _holding(second, big["member_ids"][1:])
    assert kept["prose_key"] != big["prose_key"], "the exact key missed"
    assert (kept["summary"], kept["prose_source"]) == (big["summary"], "llm")
    assert kept["prose_basis"] == big["prose_basis"], "it carries what the summary was written from"


def test_the_overlap_is_measured_against_the_members_the_summary_was_written_from(monkeypatch):
    """Small changes that add up still lead to a new summary: 7 of the 9 members the summary was
    written from is 0.78, although 7 of the last pass's 8 would be 0.88."""
    calls = []
    _with(monkeypatch, _generate(calls))
    rows, t = _planted()
    first = _pass(rows, t)
    big = max(first["engrams"], key=lambda e: len(e["member_ids"]))
    second = _pass(rows, t, gone=big["member_ids"][:1], after=first)
    calls.clear()
    third = _pass(rows, t, gone=big["member_ids"][:2], after=second)
    assert len(calls) == 1 and third["prose"] == {"cached": 2, "requested": 1}
    rewritten = _holding(third, big["member_ids"][2:])
    assert rewritten["summary"] != big["summary"]
    assert len(rewritten["prose_basis"]["members"]) == 7


def test_a_near_match_must_be_asked_the_same_way(monkeypatch):
    calls = []
    _with(monkeypatch, _generate(calls))
    rows, t = _planted()
    first = _pass(rows, t)
    big = max(first["engrams"], key=lambda e: len(e["member_ids"]))
    _with(monkeypatch, _generate(calls, model="vendor/model-b"))
    calls.clear()
    assert _pass(rows, t, gone=big["member_ids"][:1], after=first)["prose"] == \
        {"cached": 0, "requested": 3}


def test_a_summary_goes_to_one_engram_at_most():
    from cognition.ng_engine.application import _basis_candidates, _closest_basis
    served = [{"prose_key": "k", "summary": "s", "prose_basis": {"ask": "a", "members": list("abcdefghij")}},
              {"prose_key": "m", "summary": " ", "prose_basis": {"ask": "a", "members": list("abc")}},
              {"prose_key": "n", "summary": "s", "prose_basis": {"ask": "a", "members": "abc"}}]
    candidates = _basis_candidates(served)
    assert [c["prose_key"] for c in candidates] == ["k"], "blank prose and malformed bases are skipped"
    index = {fp: [0] for fp in "abcdefghij"}
    nine = {"ask": "a", "members": list("abcdefghi")}
    assert _closest_basis(nine, candidates, index, set(), 0.8) == 0
    assert _closest_basis(nine, candidates, index, {0}, 0.8) is None
    assert _closest_basis({**nine, "ask": "b"}, candidates, index, set(), 0.8) is None
    assert _closest_basis({"ask": "a", "members": list("abcdefg")}, candidates, index, set(), 0.8) is None
