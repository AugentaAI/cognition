"""Synthetic records, offline encoders and a recording store."""
from __future__ import annotations

import pytest

from cognition.ng_embedder.embedding import HashingEmbedder
from cognition.ng_embedder.publisher import NoopPublisher

from embedder_helpers import SCOPE, RecordingStore, make_node   # noqa: F401 (re-exported for tests)


@pytest.fixture
def batch() -> dict:
    return {"scope": SCOPE, "turn_id": "sess-b2:1-3",
            "nodes": [make_node(1, "Ran git commit on the feature branch"),
                      make_node(2, "Deployed the embedder container to the local stack",
                                members=["user-1", "agent-claude"]),
                      make_node(3, "Verified the store rows landed idempotently")]}


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(64)


@pytest.fixture
def fingerprint() -> dict:
    return {"kind": "hashing", "model": "md5-signed-bag-64", "dim": 64}


@pytest.fixture
def store():
    return RecordingStore()


@pytest.fixture
def publisher() -> NoopPublisher:
    return NoopPublisher()
