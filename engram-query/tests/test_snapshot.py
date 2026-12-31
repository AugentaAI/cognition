"""Verify transaction boundaries and reader agreement using a fake SQL client."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from cognition.engram_query import EngramInducedQueryProcessor, EngramVanished, policy_kernel
from cognition.engram_query.search import Match
from cognition.engram_query.snapshot import SNAPSHOT_SQL, read_snapshot

SCOPE = "org:ws"


class RecordingDb:
    """A `SqlClient` double that records the block boundaries and every statement, in order."""

    endpoint = "postgres://test"

    def __init__(self, events):
        self.events = events

    @contextmanager
    def transaction(self):
        self.events.append("begin")
        try:
            yield
        finally:
            self.events.append("end")

    def exec(self, sql, params=()):
        self.events.append(("exec", sql))
        return 0

    def query(self, sql, params=()):
        self.events.append(("query", sql))
        return []


class Engrams:
    """Projection reader with an optional SQL client."""

    def __init__(self, events, db, vanished=False):
        self.events, self.sql, self.vanished = events, db, vanished

    def get_engram(self, scope, engram_id):
        self.events.append("get_engram")
        if self.vanished:
            return None
        return {"engram_id": engram_id, "born_t": "2026-01-01T00:00:00Z",
                "summary": "s", "memory_class": "procedural"}

    def ledger_data(self, scope, engram_id):
        self.events.append("ledger_data")
        return [], []

    def member_node_ids(self, scope, engram_id):
        self.events.append("member_node_ids")
        return ["n1"]

    def living_engram_ids(self, scope):
        return ["e1"]

    def is_living(self, engram):
        return True


class Nodes:
    def __init__(self, events, db=None):
        self.events = events
        if db is not None:
            self.sql = db

    def read_by_ids(self, scope, node_ids):
        self.events.append("read_by_ids")
        return [{"node_id": "n1", "text": "t", "timestamp": "2026-01-01T00:00:00Z",
                 "members": [], "frame": {}, "metadata": {}}]

    def read_all(self, scope):
        self.events.append("read_all")
        return self.read_by_ids(scope, None)


class Search:
    """Search with an optional SQL client."""

    def __init__(self, events, db):
        self.events, self.db = events, db

    def top_match(self, scope, q, *, exclude_node_ids=None):
        self.events.append("top_match")
        return Match(node={"node_id": "n1", "engram_id": "e1"}, score=0.9,
                     candidates=1, living_engrams=1)


class Embedder:
    def embed(self, text):
        return np.ones(4)


def _processor(events, db, *, search_db=None, nodes_db=None, vanished=False):
    return EngramInducedQueryProcessor(
        embedder=Embedder(), kernel=policy_kernel(),
        nodes=Nodes(events, nodes_db),
        engrams=Engrams(events, db, vanished=vanished),
        search=Search(events, search_db if search_db is not None else db))


def test_every_s2_to_s4_read_runs_inside_one_block_that_opens_with_the_isolation_statement():
    events = []
    db = RecordingDb(events)
    _processor(events, db).resolve_envelope(SCOPE, "q")
    assert events == ["begin", ("exec", SNAPSHOT_SQL), "top_match", "get_engram",
                      "ledger_data", "member_node_ids", "read_by_ids", "end"]


def test_the_block_closes_on_the_way_out_of_a_vanished_engram():
    events = []
    db = RecordingDb(events)
    with pytest.raises(EngramVanished):
        _processor(events, db, vanished=True).resolve_envelope(SCOPE, "q")
    assert events[-2:] == ["get_engram", "end"]


def test_no_block_when_the_projections_reader_has_no_sql_client():
    """Readers without snapshots use a no-op context manager."""
    events = []

    class LocalEngrams(Engrams):
        def __init__(self, events):
            super().__init__(events, db=None)
            del self.sql

    processor = EngramInducedQueryProcessor(
        embedder=Embedder(), kernel=policy_kernel(), nodes=Nodes(events),
        engrams=LocalEngrams(events), search=Search(events, db=None))
    processor.resolve_envelope(SCOPE, "q")
    assert "begin" not in events and "end" not in events
    assert events[0] == "top_match"


def test_no_block_when_the_search_is_on_a_different_client_than_the_projections():
    """A transaction is a property of ONE connection. Half a snapshot would promise a
    consistency it does not have, so a disagreement gets none rather than a partial one."""
    events = []
    db, other = RecordingDb(events), RecordingDb([])
    _processor(events, db, search_db=other).resolve_envelope(SCOPE, "q")
    assert "begin" not in events


def test_no_block_when_the_node_reader_is_on_a_different_client_even_through_a_wrapper():
    events = []
    db, other = RecordingDb(events), RecordingDb([])

    class Wrapped:
        def __init__(self, inner):
            self.inner = inner

        def read_by_ids(self, scope, node_ids):
            return self.inner.read_by_ids(scope, node_ids)

    processor = EngramInducedQueryProcessor(
        embedder=Embedder(), kernel=policy_kernel(),
        nodes=Wrapped(Nodes(events, other)), engrams=Engrams(events, db),
        search=Search(events, db))
    processor.resolve_envelope(SCOPE, "q")
    assert "begin" not in events


def test_read_snapshot_alone_is_a_context_manager_either_way():
    events = []
    db = RecordingDb(events)
    with read_snapshot(Engrams(events, db)):
        pass
    assert events == ["begin", ("exec", SNAPSHOT_SQL), "end"]
    with read_snapshot(object()):
        pass
