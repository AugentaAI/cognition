"""Core domain dataclasses of the NG vendored kernel.

Scratch data types for the vendored clustering / LLM-prose-refiner path: an
`Observation` (one depersonalized input record — verbatim text plus provenance) and a
`Cluster` (a coherent semantic region discovered over the observation graph). Both are
plain dataclasses that serialize cleanly to JSON; embeddings are deliberately kept *out*
of them and carried alongside as a numpy matrix keyed by id, so the graph and clustering
code never pays to (de)serialize vectors it already holds in memory.

(These retain the vendored v2 clustering vocabulary — `Observation`/`Cluster` — on
purpose: they are internal scratch carriers for the optional LLM prose refiner, never
serialized across the CLI/persistence boundary, whose live unit is the `ExpNode`.)

Contract
--------
Input : `<Type>.from_dict(d)` accepts a plain JSON-decoded dict; missing optional keys
        fall back to safe defaults (empty strings/lists), so older payloads load unchanged.
Output: `<instance>.to_dict()` returns a JSON-safe dict (via `dataclasses.asdict`).
        Convenience views: `Observation.effective_text` / `.effective_members`.
Pure  : dataclasses only; no I/O, no clock, no global state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class Observation:
    """A single observation with optional provenance and canonical text.

    `text` is always the verbatim original (provenance/display). `canonical_text`
    is the depersonalized predicate used for embedding, clustering, and
    summarization — stripping the leading author subject so the *same idea* from
    different members lands together instead of fragmenting by name. `members`
    accumulates the other members folded in when dedup merges a paraphrase of this
    observation, so a conclusion shared by several people credits all of them.
    """

    observation_id: str
    source_user: str
    timestamp: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    canonical_text: str = ""
    members: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Observation":
        return cls(
            observation_id=str(d["observation_id"]),
            source_user=str(d.get("source_user", "")),
            timestamp=str(d.get("timestamp", "")),
            text=str(d.get("text", "")),
            metadata=dict(d.get("metadata") or {}),
            canonical_text=str(d.get("canonical_text", "")),
            members=list(d.get("members") or []),
        )

    @property
    def effective_text(self) -> str:
        """The depersonalized predicate if we have one, else the original text."""
        return self.canonical_text or self.text

    @property
    def effective_members(self) -> List[str]:
        """Every member behind this observation: its author plus any merged in."""
        seen: List[str] = []
        for u in [self.source_user, *self.members]:
            if u and u not in seen:
                seen.append(u)
        return seen

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Cluster:
    """A coherent semantic region discovered over the observation graph."""

    cluster_id: str
    member_ids: List[str]
    centroid: List[float]
    density: float
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
