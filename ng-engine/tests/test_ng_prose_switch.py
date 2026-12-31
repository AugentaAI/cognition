"""The engram prose layer's switch, NEUROGENESIS_LLM_PROSE: off unless it says `on`.

All offline: the HTTP seam (`_http_post_json`) is replaced by a recorder, so no network is touched.
This file opts out of conftest's `_engram_prose_on`, so the switch starts unset here, as it does
in a deployment that never names it. Consent is granted by conftest; the key is set per test.
"""
import json

import pytest

from cognition.ng_engine import llm
from cognition.ng_engine.application import run_job
from cognition.ng_engine.llm import PROSE_ENV, build_llm, build_llm_summarizer_from_env
from cognition.ng_engine.persistence import _node_to_dict
from cognition.ng_engine.synthetic import planted_nodes


@pytest.fixture
def keyed(monkeypatch):
    """A deployment that could make the call: a key, and consent (from conftest)."""
    monkeypatch.setenv("NEUROGENESIS_LLM_API_KEY", "sk-test")
    monkeypatch.delenv(PROSE_ENV, raising=False)


def _record_posts(monkeypatch):
    calls = []

    def fake_post(url, body, headers, timeout):
        calls.append(body)
        return {"choices": [{"message": {"content": json.dumps(
            {"insight": "The team deploys through one pipeline.", "confidence": "high"})}}]}

    monkeypatch.setattr(llm, "_http_post_json", fake_post)
    return calls


def _job():
    nodes = planted_nodes(n_membranes=3, per_membrane=6, dim=24, spread=0.18, seed=7)[0]
    rows = [{**_node_to_dict(x), "embedding": [float(v) for v in x.embedding]} for x in nodes]
    return {"prev_snapshot": None, "exp_nodes": rows, "activations": [],
            "t_now": max(x.timestamp for x in nodes).isoformat()}


def test_unset_is_off_even_with_a_key_and_consent(keyed, capsys):
    assert build_llm_summarizer_from_env() is None
    assert capsys.readouterr().err == "", "off is the default, so it is silent"
    # The switch belongs to the engram layer, not the generator other callers build.
    assert build_llm() is not None


@pytest.mark.parametrize("value", ["", "off", "OFF", " off "])
def test_off_spellings_are_off(keyed, monkeypatch, capsys, value):
    monkeypatch.setenv(PROSE_ENV, value)
    assert build_llm_summarizer_from_env() is None
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("value", ["on", "ON", " on "])
def test_on_turns_the_layer_on(keyed, monkeypatch, value):
    monkeypatch.setenv(PROSE_ENV, value)
    summ = build_llm_summarizer_from_env()
    assert summ is not None and callable(summ.generate)


@pytest.mark.parametrize("value", ["true", "1", "yes", "enabled"])
def test_an_unknown_value_stays_off_and_warns(keyed, monkeypatch, capsys, value):
    """A typo must not start a metered call per engram, and must not pass unnoticed either."""
    monkeypatch.setenv(PROSE_ENV, value)
    assert build_llm_summarizer_from_env() is None
    assert f"invalid {PROSE_ENV}" in capsys.readouterr().err


def test_on_still_needs_the_key(monkeypatch):
    monkeypatch.delenv("NEUROGENESIS_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv(PROSE_ENV, "on")
    assert build_llm_summarizer_from_env() is None


def test_a_keyed_fold_with_prose_off_finds_clusters_and_calls_no_model(keyed, monkeypatch):
    calls = _record_posts(monkeypatch)
    off = run_job(_job())
    assert off["engrams"], "the fold still finds its claim clusters"
    assert off["prose"] is None
    assert calls == [], "prose off sends nothing to the model"
    assert {e["prose_source"] for e in off["engrams"]} == {""}
    assert all(e["summary"] for e in off["engrams"]), "each engram keeps its extractive summary"

    monkeypatch.setenv(PROSE_ENV, "on")
    on = run_job(_job())
    assert calls, "the same fold with prose on asks the model"
    assert on["prose"]["requested"] == len(on["engrams"])
    # Prose is a display layer: the switch never changes structure or the digest.
    assert on["digest"] == off["digest"]
    assert [e["engram_id"] for e in on["engrams"]] == [e["engram_id"] for e in off["engrams"]]
