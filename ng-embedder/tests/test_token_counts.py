"""Per-node token counts: counted at write time, stamped into a copy of the node metadata."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import pytest

from cognition.ng_embedder import SentenceTransformerEmbedder
from cognition.ng_embedder.core import process_batch, to_record
from cognition.ng_embedder.embedding import HashingEmbedder
from cognition.ng_embedder.tokens import (CHARS_PER_TOKEN, ESTIMATE_SOURCE, count_tokens,
                                          estimate_token_count, stamp)
from embedder_helpers import SCOPE, make_node

FP = {"kind": "hashing", "model": "md5-signed-bag-64", "dim": 64}


def _rows(store):
    return store.rows.get(SCOPE, {})


def test_the_estimate_is_ceil_of_chars_over_three_and_a_half():
    assert CHARS_PER_TOKEN == 3.5
    assert estimate_token_count("") == 0
    assert estimate_token_count("a") == 1
    assert estimate_token_count("abcdefg") == 2            # 7 / 3.5 = 2 exactly
    assert estimate_token_count("abcdefgh") == 3           # 8 / 3.5 = 2.29 -> 3


def test_an_embedder_without_a_tokenizer_gets_the_estimate():
    counts, source = count_tokens(HashingEmbedder(64), ["one two three", "x"])
    assert source == ESTIMATE_SOURCE == "estimate:chars/3.5"
    assert counts == [estimate_token_count("one two three"), 1]


class _CountingEmbedder:
    token_count_source = "tokenizer:fake"

    def count_tokens(self, texts):
        return [len(t.split()) for t in texts]


def test_an_embedder_with_a_tokenizer_is_used_and_named():
    counts, source = count_tokens(_CountingEmbedder(), ["one two three", "four"])
    assert (counts, source) == ([3, 1], "tokenizer:fake")


class _FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kw):
        self.calls.append(kw)
        return {"input_ids": [list(range(len(t.split()))) for t in texts]}


def test_the_sentence_transformer_counts_without_truncation_or_special_tokens():
    """No weights in CI: the embedder is built without its constructor and handed a fake model.
    A text far past bge-m3's 8192-token window must count as its full length."""
    emb = SentenceTransformerEmbedder.__new__(SentenceTransformerEmbedder)
    emb._count_lock = threading.Lock()
    tok = _FakeTokenizer()
    emb._counter = tok
    emb.model_name = "BAAI/bge-m3"
    long = " ".join(["word"] * 9000)
    assert emb.count_tokens(["a b c", long]) == [3, 9000]
    assert tok.calls[0]["add_special_tokens"] is False and tok.calls[0]["truncation"] is False
    assert emb.token_count_source == "tokenizer:BAAI/bge-m3"
    assert count_tokens(emb, ["a b"]) == ([2], "tokenizer:BAAI/bge-m3")


def test_shared_model_encoding_is_serialized_while_independent_counting_can_progress():
    entered, release, second_waiting = threading.Event(), threading.Event(), threading.Event()

    class Lock:
        def __init__(self):
            self.lock = threading.Lock()

        def __enter__(self):
            if self.lock.locked():
                second_waiting.set()
            self.lock.acquire()

        def __exit__(self, *args):
            self.lock.release()

    class Model:
        calls = 0

        def encode(self, text, **kwargs):
            self.calls += 1
            if self.calls == 1:
                entered.set()
                assert release.wait(3)
            return np.array([[3., 4.]] * len(text)) if isinstance(text, list) else np.array([3., 4.])

    emb = SentenceTransformerEmbedder.__new__(SentenceTransformerEmbedder)
    emb._encode_lock, emb._count_lock = Lock(), threading.Lock()
    emb._model, emb._counter = Model(), _FakeTokenizer()
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(emb.embed, "first")
        assert entered.wait(2)
        second = pool.submit(emb.embed_many, ["second", "third"])
        try:
            assert second_waiting.wait(2)
            assert emb._model.calls == 1
            assert pool.submit(emb.count_tokens, ["one two three"]).result(timeout=2) == [3]
        finally:
            release.set()
        np.testing.assert_allclose(first.result(), [0.6, 0.8])
        np.testing.assert_allclose(second.result(), [[0.6, 0.8], [0.6, 0.8]])


def test_stamp_copies_rather_than_mutates():
    node = make_node(1, "a claim")
    before = json.dumps(node, sort_keys=True)
    out = stamp(node, 7, "estimate:chars/3.5")
    assert json.dumps(node, sort_keys=True) == before         # the caller's node is untouched
    assert out["metadata"]["token_count"] == 7
    assert out["metadata"]["token_count_source"] == "estimate:chars/3.5"
    assert out["metadata"]["seq"] == node["metadata"]["seq"]  # existing metadata survives


def test_to_record_without_a_count_adds_nothing():
    rec = to_record(make_node(1, "a claim"), [1.0, 0.0], SCOPE, FP)
    assert "token_count" not in rec["metadata"] and "token_count_source" not in rec["metadata"]


def test_a_node_without_metadata_gets_some():
    node = {k: v for k, v in make_node(1, "a claim").items() if k != "metadata"}
    rec = to_record(node, [1.0, 0.0], SCOPE, FP, token_count=3, token_count_source="s")
    assert rec["metadata"] == {"token_count": 3, "token_count_source": "s"}


def test_process_batch_stamps_every_record(batch, store):
    process_batch(batch, embedder=HashingEmbedder(64), fingerprint=FP, store=store)
    rows = _rows(store)
    assert rows and all(r["metadata"]["token_count"] == estimate_token_count(r["text"])
                        for r in rows.values())
    assert {r["metadata"]["token_count_source"] for r in rows.values()} == {ESTIMATE_SOURCE}


def test_a_redelivered_batch_preserves_token_metadata(batch, store):
    """A replay preserves token counts and their provenance."""
    process_batch(batch, embedder=HashingEmbedder(64), fingerprint=FP, store=store)
    first = {k: row["metadata"].copy() for k, row in _rows(store).items()}
    process_batch(batch, embedder=HashingEmbedder(64), fingerprint=FP, store=store)
    assert {k: row["metadata"] for k, row in _rows(store).items()} == first


# ---------------------------------------------------------------- the backfill's counter

@pytest.mark.parametrize("metadata,expected", [
    ({"token_count": 12}, 12), ({"token_count": 0}, None), ({"token_count": -1}, None),
    ({"token_count": True}, None), ({"token_count": "12"}, None), ({"token_count": 2.0}, None),
    ({}, None), (None, None), ("not a dict", None),
])
def test_a_usable_stamp_is_a_positive_int(metadata, expected):
    from cognition.ng_embedder.tokens import stamped_count
    assert stamped_count(metadata) == expected


def test_the_hashing_embedder_backfills_with_the_estimate(monkeypatch):
    from cognition.ng_embedder.tokens import ESTIMATE_SOURCE, counter_from_env, estimate_token_count
    monkeypatch.delenv("NG_EMBEDDER", raising=False)
    count, source = counter_from_env()
    assert source == ESTIMATE_SOURCE
    assert count(["abcdefg", "x" * 70]) == [estimate_token_count("abcdefg"), 20]


def test_a_sentence_transformer_backfills_with_its_tokenizer_alone(monkeypatch):
    """The same tokenizer `SentenceTransformerEmbedder` counts with, and the same source tag, but
    no model weights: `AutoTokenizer` only, no special tokens, no truncation."""
    import sys
    import types
    from cognition.ng_embedder.tokens import counter_from_env
    loaded = []

    class _Auto:
        @staticmethod
        def from_pretrained(name):
            loaded.append(name)
            return _FakeTokenizer()
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=_Auto))
    monkeypatch.setenv("NG_EMBEDDER", "bge-m3")
    monkeypatch.delenv("NG_EMBEDDER_MODEL", raising=False)
    count, source = counter_from_env()
    assert loaded == ["BAAI/bge-m3"] and source == "tokenizer:BAAI/bge-m3"
    long = " ".join(["word"] * 9000)
    assert count(["a b c", long]) == [3, 9000]


def test_an_unknown_embedder_is_refused(monkeypatch):
    from cognition.ng_embedder.tokens import counter_from_env
    monkeypatch.setenv("NG_EMBEDDER", "mystery")
    with pytest.raises(ValueError):
        counter_from_env()
