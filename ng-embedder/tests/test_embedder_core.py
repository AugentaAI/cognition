"""Embedding, record serialization and callback order."""
from __future__ import annotations

import json
import math

import pytest

from cognition.ng_embedder.core import process_batch, to_record, validate_batch
from cognition.ng_embedder.embedding import HashingEmbedder
from embedder_helpers import SCOPE, make_node


def _rows(store, scope=SCOPE):
    return store.rows.get(scope, {})


def test_record_contract(batch, embedder, fingerprint, store, publisher):
    result = process_batch(batch, embedder=embedder, fingerprint=fingerprint,
                           store=store, publisher=publisher)
    assert result["count"] == 3 and result["skipped"] == []
    rows = _rows(store)
    assert len(rows) == 3
    for r in rows.values():
        assert r["node_id"]
        assert not {"id", "scope", "embedder"} & set(r), r
        assert r["embeddedAt"]
        assert len(r["embedding"]) == fingerprint["dim"]
        norm = math.sqrt(sum(x * x for x in r["embedding"]))
        # Allow for float32 rounding.
        assert abs(norm - 1.0) < 1e-6
        assert r["frame"]["class"] in ("semantic", "procedural", "episodic", "prospective")


def test_records_are_float32_exact():
    """Float32-rounded values must survive a JSON round trip."""
    import numpy as np
    node = make_node(1, "a claim")
    record = to_record(node, [0.1, 0.25, -1.0 / 3.0], SCOPE, {"kind": "t", "model": "t", "dim": 3})
    got = record["embedding"]
    assert isinstance(got, list) and all(type(x) is float for x in got)
    assert got == np.asarray([0.1, 0.25, -1.0 / 3.0], dtype=np.float32).astype(float).tolist()
    assert got[0] != 0.1 and got[1] == 0.25                    # rounded where it had to be
    assert json.loads(json.dumps(got)) == got                  # and the JSON form is exact
    # An ndarray (what a real embedder returns) and a list agree, and a float32 input is unchanged.
    assert to_record(node, np.asarray(got, dtype=np.float32), SCOPE, {})["embedding"] == got


def test_members_survive_end_to_end(batch, embedder, fingerprint, store, publisher):
    process_batch(batch, embedder=embedder, fingerprint=fingerprint,
                  store=store, publisher=publisher)
    by_id = {r["node_id"]: r for r in _rows(store).values()}
    assert by_id["claude-code:sess-b2:2"]["members"] == ["user-1", "agent-claude"]


def test_upsert_idempotent(batch, embedder, fingerprint, store, publisher):
    # Re-delivery upserts: same batch twice ⇒ one record per node_id, byte-identical embedding.
    r1 = process_batch(batch, embedder=embedder, fingerprint=fingerprint,
                       store=store, publisher=publisher)
    first = {k: v["embedding"] for k, v in _rows(store).items()}
    r2 = process_batch(batch, embedder=embedder, fingerprint=fingerprint,
                       store=store, publisher=publisher)
    rows = _rows(store)
    assert len(rows) == 3 and r1["node_ids"] == r2["node_ids"]
    assert {k: v["embedding"] for k, v in rows.items()} == first


def test_reproducible_byte_identical(embedder):
    a = HashingEmbedder(64).embed("Deployed the embedder container")
    b = HashingEmbedder(64).embed("Deployed the embedder container")
    assert a.tobytes() == b.tobytes()


def test_fingerprint_pinned_per_scope(batch, embedder, fingerprint, store, publisher):
    process_batch(batch, embedder=embedder, fingerprint=fingerprint,
                  store=store, publisher=publisher)
    other = {"kind": "bge-m3", "model": "BAAI/bge-m3", "dim": 1024}
    with pytest.raises(ValueError, match="inconsistent embedder fingerprint"):
        process_batch(batch, embedder=embedder, fingerprint=other, store=store)


def test_hollow_node_skipped_not_fatal(embedder, fingerprint, store, publisher):
    data = {"scope": SCOPE,
            "nodes": [make_node(1, "Ran git commit on the feature branch"),
                      make_node(2, "a b ?! 42")]}            # no ≥3-char token ⇒ no vector
    result = process_batch(data, embedder=embedder, fingerprint=fingerprint,
                           store=store, publisher=publisher)
    assert result["count"] == 1
    assert result["skipped"] == ["claude-code:sess-b2:2"]


def test_door_checks():
    with pytest.raises(ValueError):
        validate_batch({"nodes": [make_node(1, "x y z")]})            # no scope
    with pytest.raises(ValueError):
        validate_batch({"scope": SCOPE, "nodes": []})           # empty
    bad = make_node(1, "hello world there")
    del bad["timestamp"]
    with pytest.raises(ValueError):
        validate_batch({"scope": SCOPE, "nodes": [bad]})


def test_created_event_fires_after_persist(batch, embedder, fingerprint, store):
    calls = []

    class Capture:
        name = "capture"

        def publish_created(self, scope, node_ids):
            # "created" means persisted: the store has already accepted the rows.
            assert len(_rows(store)) == len(node_ids)
            calls.append((scope, list(node_ids)))

    process_batch(batch, embedder=embedder, fingerprint=fingerprint,
                  store=store, publisher=Capture())
    assert calls == [(SCOPE, [f"claude-code:sess-b2:{i}" for i in (1, 2, 3)])]


def test_no_publisher_still_persists_and_reports(batch, embedder, fingerprint, store):
    """Omitting the publisher still writes records and returns the same summary."""
    result = process_batch(batch, embedder=embedder, fingerprint=fingerprint, store=store)

    expected = [f"claude-code:sess-b2:{i}" for i in (1, 2, 3)]
    assert result["node_ids"] == expected
    assert result["count"] == len(expected) and result["skipped"] == []
    assert result["scope"] == SCOPE and result["embedder"] == fingerprint
    assert sorted(r["node_id"] for r in _rows(store).values()) == sorted(expected)
