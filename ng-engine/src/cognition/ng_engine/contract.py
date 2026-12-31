"""NG input contract: exp-nodes + an activation log + a reference time. Nothing else.

NG begins with exp-nodes. The caller provides three inputs.

  ExpNode        one atomic unit of experience. Carries its own embedding (or an Embedder
                 supplies one), a stable id, verbatim text, and a UTC timestamp. Redundant
                 exp-nodes are SIGNAL (they become droplet activations), not upstream noise.
  Activation     one recall event: (timestamp, node_ids, weight). Append-only; the ONLY
                 source of heat.
  reference time replay semantics: the state "as of t_now" folds ONLY events with
                 timestamp <= t_now. Future events are EXCLUDED, never clamped — the v2
                 replay hazard (future recalls scoring at full strength) is structurally
                 impossible here.

Everything in this module is deterministic and validation-first: a malformed input fails
loudly at the boundary rather than corrupting the engram space.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._kernel.activation import parse_timestamp

TimeLike = Union[str, datetime]

#: The dtype every embedding is held and compared in: node vectors, the active embedding matrix,
#: the novelty gate, spark bonds and the kNN graph. Float32 matches the precision of vectors
#: from `ng_embedder.core.to_record` and halves memory use compared with float64. Everything
#: downstream of the similarities (bond weights, heat, Laplacians, eigensolves) stays float64.
EMBEDDING_DTYPE = np.float32


def as_embedding(v) -> np.ndarray:
    """`v` as a flat EMBEDDING_DTYPE vector (no copy when it already is one)."""
    return np.asarray(v, dtype=EMBEDDING_DTYPE).ravel()


def as_utc(t: TimeLike) -> datetime:
    """Parse an ISO-8601 string (Z ok) or pass through an aware datetime, as UTC."""
    if isinstance(t, datetime):
        if t.tzinfo is None:
            return t.replace(tzinfo=timezone.utc)
        return t.astimezone(timezone.utc)
    return parse_timestamp(str(t))


def iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def days_between(t0: datetime, t1: datetime) -> float:
    """Signed elapsed days t1 - t0 (the unit every half-life in NG is expressed in)."""
    return (t1 - t0).total_seconds() / 86400.0


class HydrationMiss(LookupError):
    """A restored state needed a node's embedding and its source could not supply it.

    Snapshots carry no vectors. A caller restoring a snapshot needs the corresponding
    embeddings for its nodes. If one is missing, rebuild from the source nodes."""

    def __init__(self, node_ids):
        self.node_ids = list(node_ids)
        shown = ", ".join(repr(i) for i in self.node_ids[:5])
        more = f" (+{len(self.node_ids) - 5} more)" if len(self.node_ids) > 5 else ""
        super().__init__(f"no embedding available for {len(self.node_ids)} snapshot node(s): "
                         f"{shown}{more}")


def normalize_embedding(raw, node_id: str = "?") -> np.ndarray:
    """A node's STORED vector -> the unit EMBEDDING_DTYPE vector the engine admits it with.

    The one normalization: `ExpNode` applies it at admission, and a snapshot restore applies it to
    the same stored row when it hydrates an embedding from the node store (the snapshot
    carries no vectors) -- so a resumed fold computes with bit-identical vectors."""
    v = np.asarray(raw, dtype=np.float64).ravel()
    if v.size == 0 or not np.isfinite(v).all():
        raise ValueError(f"ExpNode {node_id!r} embedding must be finite and non-empty")
    # Pre-scale by the largest component before taking the norm: squaring a component
    # ≳1e154 overflows to +inf (→ a silent all-zero "unit" vector), and a component
    # ≲1e-200 underflows to 0 (→ a false "must be nonzero" reject). Dividing by max|v|
    # first bounds every component to [-1, 1] with the direction untouched.
    m = float(np.max(np.abs(v)))
    if not np.isfinite(m) or m <= 0:
        raise ValueError(f"ExpNode {node_id!r} embedding must be nonzero")
    v = v / m
    n = float(np.linalg.norm(v))
    if not (n > 0) or not np.isfinite(n):
        raise ValueError(f"ExpNode {node_id!r} embedding must be nonzero")
    # unit-norm: bonds read cosine geometry. Normalized in float64 (the guards above need
    # its range), then stored as EMBEDDING_DTYPE.
    return as_embedding(v / n)


@dataclass
class ExpNode:
    """One experiential node. `embedding` may be attached directly (synthetic / precomputed
    corpora — the air-tight path) or supplied later by an Embedder."""

    node_id: str
    text: str
    timestamp: datetime
    embedding: Optional[np.ndarray] = None
    members: List[str] = field(default_factory=list)
    frame: Optional[dict] = None          # optional stage-3.1 semantic frame (class/polarity/…)
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.node_id or not str(self.node_id).strip():
            raise ValueError("ExpNode requires a non-empty stable node_id")
        if not self.text or not str(self.text).strip():
            raise ValueError(f"ExpNode {self.node_id!r} requires non-empty text")
        self.timestamp = as_utc(self.timestamp)
        if self.embedding is not None:
            self.embedding = normalize_embedding(self.embedding, self.node_id)

    @classmethod
    def from_dict(cls, d: Dict) -> "ExpNode":
        return cls(node_id=str(d["node_id"]), text=str(d["text"]), timestamp=d["timestamp"],
                   embedding=(np.asarray(d["embedding"], dtype=np.float64)
                              if d.get("embedding") is not None else None),
                   members=list(d.get("members") or []),
                   frame=d.get("frame"), metadata=dict(d.get("metadata") or {}))


@dataclass
class Activation:
    """One recall event — the only way heat enters the engram space.

    `node_weights`, when given, is one relative weight per `node_ids` entry: a recall
    that ranked its evidence credits its first claims more than its last. Absent, every entry
    weighs 1, which is how every record written before it reads."""

    timestamp: datetime
    node_ids: List[str]
    weight: float = 1.0
    node_weights: Optional[List[float]] = None

    def __post_init__(self):
        self.timestamp = as_utc(self.timestamp)
        self.node_ids = [str(i) for i in (self.node_ids or [])]
        if not self.node_ids:
            raise ValueError("Activation requires at least one node_id")
        self.weight = float(self.weight)
        if not np.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Activation weight must be a positive finite number")
        if self.node_weights is not None:
            self.node_weights = [float(w) for w in self.node_weights]
            if len(self.node_weights) != len(self.node_ids):
                raise ValueError("Activation node_weights must give one weight per node_id")
            if not all(np.isfinite(w) and w > 0 for w in self.node_weights):
                raise ValueError("Activation node_weights must be positive finite numbers")


# Event-stream ordering: arrivals before activations at the same instant (an experience must
# exist before it can be relived), then input sequence for a total, stable order.
_KIND_ORDER = {"arrival": 0, "activation": 1}


def merge_streams(nodes: Sequence[ExpNode], activations: Sequence[Activation]
                  ) -> List[Tuple[datetime, str, object]]:
    """Deterministically merge the two input streams into one time-ordered event list."""
    events: List[Tuple[datetime, int, int, str, object]] = []
    for seq, n in enumerate(nodes):
        events.append((n.timestamp, _KIND_ORDER["arrival"], seq, "arrival", n))
    for seq, a in enumerate(activations):
        events.append((a.timestamp, _KIND_ORDER["activation"], seq, "activation", a))
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    return [(t, kind, obj) for (t, _, _, kind, obj) in events]


def replay_window(events: List[Tuple[datetime, str, object]], t_now: TimeLike
                  ) -> List[Tuple[datetime, str, object]]:
    """Keep only events with timestamp <= t_now. THE replay guard: the state 'as of t_now'
    can never see the future."""
    t = as_utc(t_now)
    return [e for e in events if e[0] <= t]


class PassthroughEmbedder:
    """The air-tight embedder: exp-nodes carry their own vectors; no model, no network.
    Raises if any node arrives without one (fail loudly at the boundary)."""

    def resolve(self, node: ExpNode) -> np.ndarray:
        if node.embedding is None:
            raise ValueError(f"ExpNode {node.node_id!r} has no embedding and "
                             f"PassthroughEmbedder cannot synthesize one")
        return node.embedding


def validate_inputs(nodes: Sequence[ExpNode], activations: Sequence[Activation]) -> Dict:
    """Boundary validation of a whole batch; returns an interpretable summary dict."""
    ids = [n.node_id for n in nodes]
    dupes = sorted(k for k, v in Counter(ids).items() if v > 1)
    if dupes:
        raise ValueError(f"duplicate node_id(s) in exp-node stream: {dupes} — ids must be "
                         f"unique (re-experiences belong in the activation log or arrive as "
                         f"NEW nodes and become droplets)")
    dims = {n.embedding.size for n in nodes if n.embedding is not None}
    if len(dims) > 1:
        raise ValueError(f"inconsistent embedding dimensions: {sorted(dims)}")
    known = set(ids)
    referenced = {i for a in activations for i in a.node_ids}
    summary = {
        "n_nodes": len(nodes),
        "n_activations": len(activations),
        "embedding_dim": (dims.pop() if dims else None),
        "activation_ids_unknown_at_ingress": sorted(referenced - known),
    }
    if nodes:
        summary["t_first"] = iso(min(n.timestamp for n in nodes))
        summary["t_last"] = iso(max(n.timestamp for n in nodes))
    else:
        summary["t_first"] = None
        summary["t_last"] = None
    return summary
