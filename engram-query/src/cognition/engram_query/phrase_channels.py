"""Observe how query phrases overlap retrieved notes without changing the answer.

For each delivered note a rule may match, mismatch or be unknown if the
text has no current rule coverage. Reports contain counts only.
"""
from __future__ import annotations

from hashlib import sha256
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

CHANNELS = ("identifier", "time", "quantity", "location")
#: The location kinds whose values nest, so a constraint also matches values beneath it.
NESTED_PREFIXES = ("path:", "url:")
#: Relative tolerance for a quantity constraint (512 MiB matches 512 MiB however it was written).
QUANTITY_TOLERANCE = 0.01
#: Nodes returned per constraint. A shadow measures overlap; it does not need every hit.
DEFAULT_HIT_LIMIT = 200
STATES = ("match", "mismatch", "unknown")


@dataclass(frozen=True)
class Constraint:
    """One query phrase as a predicate over stored phrases. ``i`` is its position in the query."""

    i: int
    channel: str
    value: str
    t_from: Optional[datetime] = None
    t_to: Optional[datetime] = None
    num: Optional[float] = None

    @property
    def prefix(self) -> Optional[str]:
        """The LIKE pattern for values beneath this one, or ``None``."""
        if self.channel != "location" or not self.value.startswith(NESTED_PREFIXES):
            return None
        escaped = self.value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return f"{escaped}/%"

    @property
    def tolerance(self) -> Optional[float]:
        return None if self.num is None else abs(self.num) * QUANTITY_TOLERANCE

    def matches(self, row: Mapping) -> bool:
        """Apply the channel predicate to an annotated row."""
        if row.get("type") != self.channel:
            return False
        value = row.get("value_norm") or ""
        if self.channel in ("identifier", "location"):
            return value == self.value or (self.prefix is not None
                                           and value.startswith(self.value + "/"))
        if self.channel == "time":
            t_from, t_to = _parse(row.get("t_from")), _parse(row.get("t_to"))
            return (t_from is not None and t_to is not None and self.t_from is not None
                    and self.t_to is not None and t_from < self.t_to and t_to > self.t_from)
        if self.channel == "quantity":
            num = row.get("num_value")
            return (value == self.value and num is not None and self.num is not None
                    and abs(float(num) - self.num) <= self.tolerance)
        return False

    def document(self) -> dict:
        return {"i": self.i, "channel": self.channel, "value": self.value,
                "prefix": self.prefix,
                "t_from": _iso(self.t_from), "t_to": _iso(self.t_to),
                "num": self.num, "tol": self.tolerance}


def _iso(value: Optional[datetime]) -> Optional[str]:
    return None if value is None else value.astimezone(timezone.utc).isoformat()


def _parse(value) -> Optional[datetime]:
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def query_constraints(query: str, asked_at=None) -> List[Constraint]:
    """The rule pass over ``query``, as constraints. ``asked_at`` anchors relative time words
    ("yesterday"); without it they are skipped, as on the write side."""
    from cognition.phrases import annotate_rule
    out: List[Constraint] = []
    seen: Set[Tuple[str, str]] = set()
    for phrase in annotate_rule(query or "", asked_at):
        if phrase.type not in CHANNELS or (phrase.type, phrase.value_norm) in seen:
            continue
        seen.add((phrase.type, phrase.value_norm))
        out.append(Constraint(len(out), phrase.type, phrase.value_norm, phrase.t_from,
                              phrase.t_to, phrase.num_value))
    return out


class LocalPhraseChannels:
    """In-memory phrase lookups over a reader with phrase annotations."""

    name = "local"

    def __init__(self, nodes) -> None:
        self.nodes = nodes

    def _rows(self, scope: str, node_ids: Optional[Iterable[str]] = None) -> List[dict]:
        ids = (list(node_ids) if node_ids is not None
               else [r["node_id"] for r in self.nodes.read_index(scope)])
        return self.nodes.read_phrases(scope, ids)

    def hits(self, scope: str, constraints: Sequence[Constraint],
             limit: int = DEFAULT_HIT_LIMIT) -> Tuple[Dict[int, List[str]], Dict[int, int]]:
        if not constraints:
            return {}, {}
        rows = self._rows(scope)
        found: Dict[int, List[str]] = {}
        totals: Dict[int, int] = {}
        for c in constraints:
            ids = sorted({r["node_id"] for r in rows if c.matches(r)})
            if ids:
                found[c.i], totals[c.i] = ids[:limit], min(len(ids), limit + 1)
        return found, totals

    def delivered(self, scope: str, constraints: Sequence[Constraint],
                  node_ids: Sequence[str]) -> Tuple[Set[Tuple[int, str]], Dict[str, Set[str]]]:
        if not constraints or not node_ids:
            return set(), {}
        rows = self._rows(scope, node_ids)
        matched = {(c.i, r["node_id"]) for c in constraints for r in rows if c.matches(r)}
        texts = {r["node_id"]: r.get("text") or "" for r in self.nodes.read_by_ids(scope, node_ids)}
        covered = {cov["node_id"]: set(cov["unknown_types"])
                   for cov in self.nodes.read_coverage(scope, node_ids)
                   if cov["source"] == "rule" and cov["node_id"] in texts
                   and cov["text_sha"] == sha256(texts[cov["node_id"]].encode()).hexdigest()}
        return matched, covered


def resolve_channels(nodes) -> Optional[object]:
    """Look through reader wrappers to find an optional phrase index."""
    reader = nodes
    while (inner := getattr(reader, "inner", None)) is not None:
        reader = inner
    if all(hasattr(reader, m) for m in ("read_phrases", "read_coverage", "read_index", "read_by_ids")):
        return LocalPhraseChannels(reader)
    return None


# ------------------------------------------------------------------ the shadow

@dataclass
class ShadowReport:
    """Counts only. ``hits`` are per channel: every node matching a constraint, split by whether
    recall delivered it, held it in the matched engram but cut it for budget, or never reached
    it. ``delivered_states`` are per channel, over (delivered node, constraint) pairs."""

    constraints: Counter = field(default_factory=Counter)
    hits: Dict[str, Counter] = field(default_factory=dict)
    capped: bool = False
    delivered_states: Dict[str, Counter] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def constrained(self) -> bool:
        return sum(self.constraints.values()) > 0

    def as_dict(self) -> dict:
        return {"constraints": dict(self.constraints),
                "hits": {k: dict(v) for k, v in self.hits.items()},
                "capped": self.capped,
                "delivered_states": {k: dict(v) for k, v in self.delivered_states.items()},
                "error": self.error}


def observe(channels, scope: str, constraints: Sequence[Constraint], *,
            member_ids: Iterable[str], delivered_ids: Iterable[str],
            limit: int = DEFAULT_HIT_LIMIT) -> ShadowReport:
    """What the phrase channels would have added to this recall. Never raises."""
    report = ShadowReport()
    try:
        if channels is None or not constraints:
            return report
        report.constraints.update(c.channel for c in constraints)
        delivered = set(delivered_ids)
        members = set(member_ids)
        found, totals = channels.hits(scope, constraints, limit)
        by_channel: Dict[str, Set[str]] = {}
        for c in constraints:
            by_channel.setdefault(c.channel, set()).update(found.get(c.i, ()))
            report.capped |= totals.get(c.i, 0) > limit
        for channel, ids in by_channel.items():
            report.hits[channel] = Counter(
                "delivered" if n in delivered else "engram" if n in members else "outside"
                for n in ids)
        matched, covered = channels.delivered(scope, constraints, sorted(delivered))
        for c in constraints:
            states = report.delivered_states.setdefault(c.channel, Counter())
            for node_id in delivered:
                if (c.i, node_id) in matched:
                    states["match"] += 1
                elif node_id in covered and c.channel not in covered[node_id]:
                    states["mismatch"] += 1
                else:
                    states["unknown"] += 1
    except Exception as e:  # noqa: BLE001 -- a shadow must never fail a recall
        report.error = type(e).__name__
    return report
