"""`snapshot_text` writes the bytes `snapshot_parts` writes.

A stored checkpoint is verified by the sha256 of its text and nothing else, so the encoder that
builds the text one section at a time has to produce exactly what `json.dumps(body,
sort_keys=True, ensure_ascii=False)` produces: one different byte is a checkpoint no build can
resume, and a different digest for the same state breaks "continuation equals genesis". These
tests hold the two encoders equal on states that reach every branch of the sectioned one: active,
cold and merged nodes, an empty space, and text outside ASCII, Latin-1 and the BMP.
"""
from __future__ import annotations

import hashlib
import json
from datetime import timedelta

import numpy as np
import pytest

from cognition.ng_engine import persistence
from cognition.ng_engine.application import run_job
from cognition.ng_engine.contract import Activation, ExpNode
from cognition.ng_engine.persistence import (_canonical, _snapshot_body, _snapshot_sections,
                                           load_snapshot, restore, embedding_source_from,
                                           snapshot_parts, snapshot_text)
from cognition.ng_engine.pipeline import NGConfig, NGState, replay
from cognition.ng_engine.synthetic import T0

DIM = 32
CFG = NGConfig(k=4, kmax=10, min_membrane_size=2, consolidate_every_days=1.0,
               bond_half_life_days=1.5, heat_half_life_days=1.0,
               preserve_distinct_observations=True)
#: Outside ASCII, outside Latin-1, and outside the BMP: the three widths CPython stores a str at.
AWKWARD = ["café résumé", "“ship it” — she said", "launch \U0001F680 day",
           'a "quoted" \\ backslash', "tab\there", "中文 claim"]


def _near(anchor, rng, spread=0.25):
    v = anchor + spread * rng.standard_normal(DIM)
    return v / np.linalg.norm(v)


def _nodes():
    rng = np.random.default_rng(42)
    anchors = np.eye(DIM)[[0, 8, 16]]
    nodes = [ExpNode(f"a{i:02d}", f"topic A claim {i} {AWKWARD[i % len(AWKWARD)]}", T0,
                     _near(anchors[0], rng), metadata={"token_count": 9, "note": AWKWARD[i % 3]})
             for i in range(20)]
    # Topic B is never recalled: its bonds decay and its nodes go to cold storage.
    nodes += [ExpNode(f"b{i:02d}", f"topic B claim {i}", T0, _near(anchors[1], rng),
                      members=[f"experience:{i}"]) for i in range(20)]
    nodes += [ExpNode(f"c{i:02d}", f"topic C claim {i}", T0 + timedelta(hours=6 * (i + 1)),
                      _near(anchors[2], rng)) for i in range(40)]
    return nodes


def _states():
    nodes = _nodes()
    recall = [Activation(T0 + timedelta(days=d, hours=1), ["a00", "a01", "a02"], 1.0) for d in range(1, 12)]
    with_cold = replay(nodes, recall, T0 + timedelta(days=14), CFG)
    fresh = replay(nodes, [], T0 + timedelta(days=11), CFG)
    # A merged droplet: the same claim arriving twice, with distinct observations folded off.
    merging = NGConfig(k=4, kmax=10, min_membrane_size=2, consolidate_every_days=1.0)
    twin = ExpNode("a00-again", nodes[0].text, T0 + timedelta(hours=1), nodes[0].embedding)
    with_merged = replay(nodes[:20] + [twin], [], T0 + timedelta(days=1), merging)
    return {"cold": with_cold, "fresh": fresh, "merged": with_merged, "empty": NGState(CFG)}


STATES = _states()


def test_the_fixture_reaches_every_branch():
    assert STATES["cold"].cold.nodes, "no node went cold: the cold branch is untested"
    assert STATES["merged"].merged, "no droplet merged: the merged branch is untested"
    assert STATES["fresh"].nodes and not STATES["empty"].nodes
    assert any(ord(ch) > 0xFFFF for n in STATES["cold"].nodes.values() for ch in n.text)


@pytest.mark.parametrize("name", sorted(STATES))
def test_the_sectioned_text_is_the_canonical_text_byte_for_byte(name):
    state = STATES[name]
    body, canonical, digest = snapshot_parts(state)
    text, sectioned_digest = snapshot_text(state)
    assert text.encode("utf-8") == canonical.encode("utf-8")
    assert text == _canonical(_snapshot_body(state))
    assert sectioned_digest == digest == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert json.loads(text) == body


def test_the_table_of_sections_is_the_whole_body():
    """One table feeds both encoders. A key the sectioned one skipped would still be a key the
    dict has, and this is where that shows."""
    state = STATES["cold"]
    assert set(_snapshot_sections(state)) == set(_snapshot_body(state)) == set(json.loads(snapshot_text(state)[0]))
    assert {"nodes", "merged", "cold"} <= set(_snapshot_sections(state))


def test_a_restore_reads_the_sectioned_text():
    state = STATES["cold"]
    text, digest = snapshot_text(state)
    again = restore(load_snapshot(text, digest), embedding_source=embedding_source_from(state))
    assert snapshot_text(again) == (text, digest)


def test_the_durable_job_stores_the_sectioned_text_and_the_dict_job_agrees():
    job = {"exp_nodes": [{"node_id": n.node_id, "text": n.text, "timestamp": n.timestamp.isoformat(),
                          "embedding": n.embedding.tolist(), "metadata": dict(n.metadata)}
                         for n in _nodes()],
           "activations": [], "t_now": (T0 + timedelta(days=11)).isoformat(),
           "embedder": {"kind": "passthrough"}, "prose_mode": "disabled",
           "cfg": persistence._cfg_to_dict(CFG)}
    durable = run_job({**job, "include_snapshot_dict": False})
    with_dict = run_job({**job, "include_snapshot_dict": True})
    assert durable["snapshot"] is None and with_dict["snapshot"] is not None
    assert durable["snapshot_text"] == with_dict["snapshot_text"]
    assert durable["digest"] == with_dict["digest"] == with_dict["snapshot"]["digest"]


def test_the_sectioned_encoder_never_builds_the_whole_body(monkeypatch):
    """The point of it: the dict of every node is what it exists not to hold."""
    def refuse(_state):
        raise AssertionError("snapshot_text built the whole body")
    monkeypatch.setattr(persistence, "_snapshot_body", refuse)
    text, _ = snapshot_text(STATES["cold"])
    assert text.startswith('{"alias": ')
