"""Snapshot schema 5: no node embeddings, encoded once, verified by its bytes,
membranes re-formed lazily, vectors hydrated from a source.

Node embeddings were 90% of a snapshot's bytes and already live in the node store, and every pass
JSON-encoded the whole state three times (a digest on restore, a digest on snapshot, the stored
text) and parsed it twice. These tests pin the replacement: one canonical text whose digest is
sha256 of exactly those bytes, a restore that reads vectors back through an `EmbeddingSource`, and
the failure mode when it cannot.
"""
from __future__ import annotations

import hashlib
import json
from datetime import timedelta

import numpy as np
import pytest

from cognition.ng_engine import pipeline as P
from cognition.ng_engine.application import run_job
from cognition.ng_engine.contract import Activation, ExpNode, HydrationMiss, normalize_embedding
from cognition.ng_engine.persistence import (SCHEMA_VERSION, _node_to_dict, embedding_source_from,
                                           load_snapshot, restore, resume, snapshot,
                                           snapshot_parts)
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import T0

DIM = 32
CFG = NGConfig(k=4, kmax=10, min_membrane_size=2, consolidate_every_days=1.0,
               bond_half_life_days=1.5, heat_half_life_days=1.0,
               preserve_distinct_observations=True)


def _near(anchor, rng, spread=0.25):
    v = anchor + spread * rng.standard_normal(DIM)
    return v / np.linalg.norm(v)


def _scenario():
    """Topic B is never recalled and decays to cold storage; a day-12 recall reborns b00."""
    rng = np.random.default_rng(42)
    anchors = np.eye(DIM)[[0, 8, 16]]
    nodes = [ExpNode(f"a{i:02d}", f"topic A claim {i}", T0, _near(anchors[0], rng))
             for i in range(20)]
    nodes += [ExpNode(f"b{i:02d}", f"topic B claim {i}", T0, _near(anchors[1], rng))
              for i in range(20)]
    nodes += [ExpNode(f"c{i:02d}", f"topic C claim {i}", T0 + timedelta(hours=6 * (i + 1)),
                      _near(anchors[2], rng)) for i in range(40)]
    acts = [Activation(T0 + timedelta(days=d, hours=1), ["a00", "a01", "a02"], 1.0)
            for d in range(1, 11)]
    acts.append(Activation(T0 + timedelta(days=10, hours=2), ["b00"], 1.0))
    return nodes, acts


def test_the_stored_text_carries_no_embedding_and_is_what_its_digest_hashes():
    nodes, acts = _scenario()
    state = replay(nodes, acts, T0 + timedelta(days=9), CFG)
    assert len(state.cold) > 0, "the scenario must put nodes in cold storage"
    body, text, digest = snapshot_parts(state)
    assert body["schema_version"] == SCHEMA_VERSION == 6
    assert "digest" not in body
    assert '"embedding"' not in text                                  # active, cold, merged: none
    assert digest == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert text == json.dumps(body, sort_keys=True, ensure_ascii=False)   # canonical
    assert snapshot(state)["digest"] == digest                        # the dict form agrees


def test_load_snapshot_verifies_the_bytes_before_parsing():
    nodes, acts = _scenario()
    _, text, digest = snapshot_parts(replay(nodes, acts, T0 + timedelta(days=3), CFG))
    assert load_snapshot(text, digest)["schema_version"] == SCHEMA_VERSION
    with pytest.raises(ValueError, match="digest mismatch"):
        load_snapshot(text.replace('"epochs": ', '"epochs":  ', 1), digest)


def test_a_restore_hydrates_active_vectors_bit_for_bit_and_leaves_cold_ones_alone():
    nodes, acts = _scenario()
    state = replay(nodes, acts, T0 + timedelta(days=9), CFG)
    asked = []
    source = embedding_source_from(nodes)

    def spying(ids):
        asked.append(list(ids))
        return source(ids)

    back = restore(json.loads(json.dumps(snapshot(state))), embedding_source=spying)
    assert asked == [state.ids]                                       # ONE batch, active only
    assert np.array_equal(back.emb, state.emb)
    assert all(n.embedding is None for n in back.cold.nodes.values())
    assert all(n.embedding is None for n in back.merged.values())


def test_a_reborn_cold_node_is_hydrated_at_rebirth_from_the_same_source():
    nodes, acts = _scenario()
    t1 = T0 + timedelta(days=9)
    state = replay(nodes, acts, t1, CFG)
    assert "b00" in state.cold.nodes
    later = [a for a in acts if a.timestamp > t1]
    on = resume(snapshot(state), [], later, T0 + timedelta(days=11), CFG,
                embedding_source=embedding_source_from(nodes))
    assert "b00" in on.nodes                                          # reborn, with its vector
    want = next(n.embedding for n in nodes if n.node_id == "b00")
    assert np.array_equal(on.nodes["b00"].embedding, want)


def test_a_missing_vector_is_a_hydration_miss_never_a_silent_fold():
    nodes, acts = _scenario()
    t1 = T0 + timedelta(days=9)
    state = replay(nodes, acts, t1, CFG)
    snap = snapshot(state)
    full = embedding_source_from(nodes)
    gone = state.ids[3]
    with pytest.raises(HydrationMiss) as miss:
        restore(snap, embedding_source=lambda ids: {i: v for i, v in full(ids).items()
                                                    if i != gone})
    assert miss.value.node_ids == [gone]
    with pytest.raises(HydrationMiss):
        restore(snap)                                                 # no source at all
    # a cold node is only needed at rebirth, so a source without it restores fine -- and misses
    # exactly when the recall reaches it
    active_only = lambda ids: {i: v for i, v in full(ids).items() if i != "b00"}
    later = [a for a in acts if a.timestamp > t1]
    with pytest.raises(HydrationMiss) as miss:
        resume(snap, [], later, T0 + timedelta(days=11), CFG, embedding_source=active_only)
    assert miss.value.node_ids == ["b00"]


def test_a_consolidating_resume_forms_membranes_once_not_twice(monkeypatch):
    nodes, acts = _scenario()
    t1 = T0 + timedelta(days=4)
    state = replay(nodes, acts, t1, CFG)
    calls = []
    real = P.form_membranes_for
    monkeypatch.setattr(P, "form_membranes_for", lambda *a, **k: calls.append(1) or real(*a, **k))
    on = resume(snapshot(state), [n for n in nodes if n.timestamp > t1],
                [a for a in acts if a.timestamp > t1], t1 + timedelta(hours=12), CFG,
                embedding_source=embedding_source_from(nodes))
    assert on.mset is not None
    assert len(calls) == 1                                            # the consolidation's only


def test_an_identity_resume_still_reports_the_restored_membranes():
    """No event, no consolidation: the lazy membrane set is formed on first read, from the restored
    bonds -- the same set an eager restore built."""
    nodes, acts = _scenario()
    state = replay(nodes, acts, T0 + timedelta(days=4), CFG)
    same = resume(snapshot(state), [], [], state.t_last, CFG,
                  embedding_source=embedding_source_from(nodes))
    assert same._membranes_stale                                      # nothing formed yet
    assert same.summary() == state.summary()
    assert [sorted(m.member_ids) for m in same.mset.membranes] == \
           [sorted(m.member_ids) for m in state.mset.membranes]


def test_normalize_embedding_is_what_admission_applies():
    raw = np.random.default_rng(3).standard_normal(DIM).astype(np.float32)
    admitted = ExpNode("x", "a claim", T0, raw).embedding
    assert np.array_equal(normalize_embedding(raw, "x"), admitted)


def test_run_job_returns_the_text_alone_when_the_dict_is_not_wanted():
    nodes, _ = _scenario()
    records = [{**_node_to_dict(n), "embedding": [float(x) for x in n.embedding]}
               for n in nodes[:30]]
    job = {"exp_nodes": records, "t_now": "2026-01-03T00:00:00Z", "include_snapshot_dict": False,
           "cfg": {"k": 4, "kmax": 10, "min_membrane_size": 2}}
    lean = run_job(job)
    full = run_job({**job, "include_snapshot_dict": True})
    assert lean["snapshot"] is None
    assert lean["snapshot_text"] == full["snapshot_text"]
    assert lean["digest"] == full["digest"] == full["snapshot"]["digest"]
    assert lean["t_last"] == full["snapshot"]["t_last"]
    # and a continuation from that text, verified by its digest, needs only the node records
    nxt = run_job({"prev_snapshot": lean["snapshot_text"], "prev_digest": lean["digest"],
                   "prev_nodes": records, "exp_nodes": [], "t_now": "2026-01-04T00:00:00Z",
                   "cfg": {"k": 4, "kmax": 10, "min_membrane_size": 2}})
    assert nxt["summary"]["epochs"] > lean["summary"]["epochs"]
    with pytest.raises(ValueError, match="digest mismatch"):
        run_job({"prev_snapshot": lean["snapshot_text"], "prev_digest": "0" * 64,
                 "prev_nodes": records, "exp_nodes": [], "t_now": "2026-01-04T00:00:00Z"})
