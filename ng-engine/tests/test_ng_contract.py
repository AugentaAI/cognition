"""Tests for cognition/ng_engine/contract.py — the NG input contract.

Pins down: ExpNode/Activation boundary validation, deterministic stream
merging, the replay-window guard (no future leakage), batch validation,
the passthrough embedder, and signed day arithmetic. All timestamps are
explicit (no wall clock); all data is synthetic and deterministic.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from cognition.ng_engine.contract import (
    Activation,
    ExpNode,
    PassthroughEmbedder,
    as_utc,
    days_between,
    iso,
    merge_streams,
    replay_window,
    validate_inputs,
)

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _node(nid="n1", text="hello", ts=T0, emb=(1.0, 0.0, 0.0), **kw):
    return ExpNode(node_id=nid, text=text, timestamp=ts,
                   embedding=np.asarray(emb, dtype=np.float64), **kw)


# ---------------------------------------------------------------- ExpNode

def test_expnode_empty_id_raises():
    """A node without a stable id must be rejected at the boundary."""
    with pytest.raises(ValueError):
        ExpNode(node_id="", text="x", timestamp=T0)


def test_expnode_whitespace_id_raises():
    """A whitespace-only id is as empty as an empty string."""
    with pytest.raises(ValueError):
        ExpNode(node_id="   ", text="x", timestamp=T0)


def test_expnode_empty_text_raises():
    """A node without verbatim text carries no experience and must be rejected."""
    with pytest.raises(ValueError):
        ExpNode(node_id="n1", text="", timestamp=T0)


def test_expnode_whitespace_text_raises():
    """Whitespace-only text is empty text."""
    with pytest.raises(ValueError):
        ExpNode(node_id="n1", text=" \n\t ", timestamp=T0)


def test_expnode_nan_embedding_raises():
    """A NaN component would poison every cosine bond — must fail loudly."""
    with pytest.raises(ValueError):
        _node(emb=(1.0, float("nan"), 0.0))


def test_expnode_inf_embedding_raises():
    """An infinite component is non-finite and must be rejected."""
    with pytest.raises(ValueError):
        _node(emb=(np.inf, 0.0))


def test_expnode_zero_embedding_raises():
    """The zero vector has no direction; unit-normalization is undefined."""
    with pytest.raises(ValueError):
        _node(emb=(0.0, 0.0, 0.0))


def test_expnode_empty_embedding_raises():
    """A zero-length vector carries no geometry and must be rejected."""
    with pytest.raises(ValueError):
        _node(emb=())


def test_expnode_embedding_unit_normalized():
    """Any attached embedding is rescaled to unit L2 norm (cosine geometry)."""
    n = _node(emb=(3.0, 4.0))
    assert n.embedding.shape == (2,)
    assert np.allclose(n.embedding, [0.6, 0.8])
    assert np.isclose(np.linalg.norm(n.embedding), 1.0)


def test_expnode_embedding_raveled_to_1d():
    """A (1, d) row vector is flattened to a 1-D array of size d."""
    n = _node(emb=np.array([[0.0, 2.0, 0.0]]))
    assert n.embedding.ndim == 1
    assert np.allclose(n.embedding, [0.0, 1.0, 0.0])


def test_expnode_none_embedding_allowed():
    """embedding=None is legal at construction; an Embedder may supply it later."""
    n = ExpNode(node_id="n1", text="x", timestamp=T0)
    assert n.embedding is None


def test_expnode_timestamp_string_with_z():
    """An ISO string with trailing Z parses to the same aware UTC instant."""
    n = ExpNode(node_id="n1", text="x", timestamp="2026-01-01T12:00:00Z")
    assert n.timestamp == T0
    assert n.timestamp.tzinfo is not None
    assert n.timestamp.utcoffset() == timedelta(0)


def test_expnode_timestamp_naive_datetime_assumed_utc():
    """A naive datetime is interpreted as UTC (not local time)."""
    n = ExpNode(node_id="n1", text="x", timestamp=datetime(2026, 1, 1, 12, 0, 0))
    assert n.timestamp == T0
    assert n.timestamp.tzinfo is not None


def test_expnode_timestamp_aware_datetime_converted_to_utc():
    """An aware non-UTC datetime is converted to the equivalent UTC instant."""
    est = timezone(timedelta(hours=-5))
    n = ExpNode(node_id="n1", text="x",
                timestamp=datetime(2026, 1, 1, 7, 0, 0, tzinfo=est))
    assert n.timestamp == T0
    assert n.timestamp.utcoffset() == timedelta(0)


def test_expnode_from_dict_roundtrip():
    """from_dict builds a validated node (normalized embedding, parsed timestamp)."""
    n = ExpNode.from_dict({"node_id": "a", "text": "t",
                           "timestamp": "2026-01-01T12:00:00Z",
                           "embedding": [0.0, 5.0]})
    assert n.timestamp == T0
    assert np.allclose(n.embedding, [0.0, 1.0])
    assert n.members == [] and n.metadata == {}


# ------------------------------------------------------------- Activation

def test_activation_empty_node_ids_raises():
    """A recall event that recalls nothing is meaningless — reject it."""
    with pytest.raises(ValueError):
        Activation(timestamp=T0, node_ids=[])


def test_activation_none_node_ids_raises():
    """node_ids=None normalizes to empty and must be rejected."""
    with pytest.raises(ValueError):
        Activation(timestamp=T0, node_ids=None)


def test_activation_zero_weight_raises():
    """weight=0 injects no heat and is disallowed (must be strictly positive)."""
    with pytest.raises(ValueError):
        Activation(timestamp=T0, node_ids=["n1"], weight=0.0)


def test_activation_negative_weight_raises():
    """Negative heat is disallowed."""
    with pytest.raises(ValueError):
        Activation(timestamp=T0, node_ids=["n1"], weight=-1.0)


def test_activation_nan_weight_raises():
    """A NaN weight is non-finite and must be rejected."""
    with pytest.raises(ValueError):
        Activation(timestamp=T0, node_ids=["n1"], weight=float("nan"))


def test_activation_inf_weight_raises():
    """An infinite weight is non-finite and must be rejected."""
    with pytest.raises(ValueError):
        Activation(timestamp=T0, node_ids=["n1"], weight=float("inf"))


def test_activation_normalizes_ids_and_timestamp():
    """node_ids are coerced to strings; timestamp parsed to aware UTC."""
    a = Activation(timestamp="2026-01-01T12:00:00Z", node_ids=[1, "n2"], weight=2)
    assert a.node_ids == ["1", "n2"]
    assert a.timestamp == T0
    assert isinstance(a.weight, float) and a.weight == 2.0


# ----------------------------------------------------------- merge_streams

def test_merge_streams_total_time_order():
    """Events come back sorted by timestamp regardless of input order."""
    n1 = _node("a", ts=T0 + timedelta(hours=2))
    n2 = _node("b", ts=T0)
    act = Activation(timestamp=T0 + timedelta(hours=1), node_ids=["b"])
    events = merge_streams([n1, n2], [act])
    assert [e[0] for e in events] == sorted(e[0] for e in events)
    assert [e[1] for e in events] == ["arrival", "activation", "arrival"]
    assert events[0][2] is n2 and events[2][2] is n1


def test_merge_streams_arrival_before_activation_same_instant():
    """At the same instant an arrival precedes an activation: an experience
    must exist before it can be relived."""
    n = _node("a", ts=T0)
    act = Activation(timestamp=T0, node_ids=["a"])
    events = merge_streams([n], [act])
    assert [e[1] for e in events] == ["arrival", "activation"]
    # Order of the input sequences must not change that.
    events2 = merge_streams([n], [act])
    assert [e[1] for e in events2] == ["arrival", "activation"]


def test_merge_streams_input_sequence_tie_break():
    """Same timestamp + same kind → input sequence order is preserved (stable)."""
    ns = [_node(f"n{i}", ts=T0) for i in range(5)]
    events = merge_streams(ns, [])
    assert [e[2].node_id for e in events] == ["n0", "n1", "n2", "n3", "n4"]
    acts = [Activation(timestamp=T0, node_ids=[f"n{i}"]) for i in range(4)]
    ev2 = merge_streams([], acts)
    assert [e[2].node_ids[0] for e in ev2] == ["n0", "n1", "n2", "n3"]


def test_merge_streams_deterministic():
    """Two identical calls yield identical event lists (no hidden state)."""
    ns = [_node(f"n{i}", ts=T0 + timedelta(minutes=i % 3)) for i in range(6)]
    acts = [Activation(timestamp=T0 + timedelta(minutes=i % 2), node_ids=[f"n{i}"])
            for i in range(4)]
    e1 = merge_streams(ns, acts)
    e2 = merge_streams(ns, acts)
    assert [(t, k, id(o)) for t, k, o in e1] == [(t, k, id(o)) for t, k, o in e2]


def test_merge_streams_empty():
    """Empty inputs merge to an empty event list."""
    assert merge_streams([], []) == []


# ---------------------------------------------------------- replay_window

def test_replay_window_excludes_future_events():
    """THE replay guard: events strictly after t_now never leak into the state."""
    past = _node("p", ts=T0 - timedelta(days=1))
    future = _node("f", ts=T0 + timedelta(microseconds=1))
    fut_act = Activation(timestamp=T0 + timedelta(days=3), node_ids=["p"])
    events = merge_streams([past, future], [fut_act])
    window = replay_window(events, T0)
    assert len(window) == 1
    assert window[0][2] is past


def test_replay_window_includes_events_at_t_now():
    """Boundary is inclusive: an event AT t_now belongs to the state as of t_now."""
    n = _node("a", ts=T0)
    act = Activation(timestamp=T0, node_ids=["a"])
    window = replay_window(merge_streams([n], [act]), T0)
    assert len(window) == 2
    assert [e[1] for e in window] == ["arrival", "activation"]


def test_replay_window_accepts_string_t_now():
    """t_now may be an ISO string (with Z) and obeys the same boundary."""
    n = _node("a", ts=T0)
    later = _node("b", ts=T0 + timedelta(seconds=1))
    window = replay_window(merge_streams([n, later], []), "2026-01-01T12:00:00Z")
    assert [e[2].node_id for e in window] == ["a"]


def test_replay_window_preserves_order():
    """Filtering keeps the merged order (it is a pure filter, not a re-sort)."""
    ns = [_node(f"n{i}", ts=T0 + timedelta(minutes=i)) for i in range(4)]
    window = replay_window(merge_streams(ns, []), T0 + timedelta(minutes=2))
    assert [e[2].node_id for e in window] == ["n0", "n1", "n2"]


# --------------------------------------------------------- validate_inputs

def test_validate_inputs_duplicate_node_id_raises_helpfully():
    """Duplicate ids are rejected, and the message names the offending ids."""
    a1 = _node("dup", ts=T0)
    a2 = _node("dup", ts=T0 + timedelta(hours=1))
    b = _node("ok", ts=T0)
    with pytest.raises(ValueError) as ei:
        validate_inputs([a1, b, a2], [])
    msg = str(ei.value)
    assert "dup" in msg
    assert "duplicate" in msg.lower()


def test_validate_inputs_inconsistent_dims_raise():
    """Mixed embedding dimensions cannot share one geometry — reject the batch."""
    n2 = _node("a", emb=(1.0, 0.0))
    n3 = _node("b", emb=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError) as ei:
        validate_inputs([n2, n3], [])
    assert "dimension" in str(ei.value).lower()


def test_validate_inputs_unknown_activation_ids_reported_not_raised():
    """Activations referencing unseen ids are surfaced in the summary, not fatal
    (nodes may arrive later in the stream)."""
    n = _node("known", ts=T0)
    act = Activation(timestamp=T0, node_ids=["known", "ghost", "phantom"])
    summary = validate_inputs([n], [act])
    assert summary["activation_ids_unknown_at_ingress"] == ["ghost", "phantom"]


def test_validate_inputs_summary_fields():
    """Summary reports counts, the shared dim, and the node time span (UTC/Z)."""
    n1 = _node("a", ts=T0, emb=(1.0, 0.0, 0.0))
    n2 = _node("b", ts=T0 + timedelta(days=1), emb=(0.0, 1.0, 0.0))
    act = Activation(timestamp=T0, node_ids=["a"])
    s = validate_inputs([n1, n2], [act])
    assert s["n_nodes"] == 2
    assert s["n_activations"] == 1
    assert s["embedding_dim"] == 3
    assert s["activation_ids_unknown_at_ingress"] == []
    assert s["t_first"] == "2026-01-01T12:00:00Z"
    assert s["t_last"] == "2026-01-02T12:00:00Z"


def test_validate_inputs_embedding_dim_none_when_no_embeddings():
    """Nodes without embeddings yield embedding_dim=None (Embedder decides later)."""
    n = ExpNode(node_id="a", text="x", timestamp=T0)
    s = validate_inputs([n], [])
    assert s["embedding_dim"] is None


# ---------------------------------------------------- PassthroughEmbedder

def test_passthrough_embedder_returns_attached_embedding():
    """The embedder is a pure passthrough for nodes that carry vectors."""
    n = _node(emb=(0.0, 2.0))
    v = PassthroughEmbedder().resolve(n)
    assert v is n.embedding
    assert np.allclose(v, [0.0, 1.0])


def test_passthrough_embedder_raises_on_missing_embedding():
    """A node with no embedding must fail loudly (no silent synthesis)."""
    n = ExpNode(node_id="bare", text="x", timestamp=T0)
    with pytest.raises(ValueError) as ei:
        PassthroughEmbedder().resolve(n)
    assert "bare" in str(ei.value)


# ----------------------------------------------------------- days_between

def test_days_between_magnitude():
    """36 hours forward is exactly 1.5 days."""
    assert days_between(T0, T0 + timedelta(hours=36)) == pytest.approx(1.5)


def test_days_between_sign():
    """days_between(t0, t1) is t1 - t0: negative when t1 precedes t0, zero at t0."""
    assert days_between(T0, T0 - timedelta(days=2)) == pytest.approx(-2.0)
    assert days_between(T0, T0) == 0.0


def test_days_between_subday_resolution():
    """Seconds resolve to fractional days (1 day = 86400 s)."""
    assert days_between(T0, T0 + timedelta(seconds=86400 + 43200)) == pytest.approx(1.5)


# -------------------------------------------------------- as_utc / iso

def test_as_utc_string_and_datetime_agree():
    """All three timestamp spellings of one instant collapse to the same UTC value."""
    est = timezone(timedelta(hours=-5))
    forms = [
        "2026-01-01T12:00:00Z",
        datetime(2026, 1, 1, 12, 0, 0),
        datetime(2026, 1, 1, 7, 0, 0, tzinfo=est),
    ]
    assert all(as_utc(f) == T0 for f in forms)


def test_iso_emits_z_suffix():
    """iso() renders UTC with a trailing Z (round-trips through as_utc)."""
    s = iso(T0)
    assert s.endswith("Z")
    assert as_utc(s) == T0
