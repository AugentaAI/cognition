"""Assemble an engram, its history and supporting experience nodes.

The query renderer and structured content projection share metadata filters
and timestamp parsing so they use the same evidence and reference date."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: Older stores can contain questions folded into the corpus. The renderer must
#: distinguish these from observations so they cannot serve as evidence of an answer.
LIVE_QUERY_SOURCE = "live-query"


def is_question(node: "ExperienceNodeFields") -> bool:
    """True for an exp-node that records a question being asked rather than an observation."""
    return (node.metadata or {}).get("source") == LIVE_QUERY_SOURCE


EXCLUDED_METADATA_KEYS = frozenset(
    {"org", "workspace", "sid", "connectorId", "connectorName", "connectorRevision",
     "connectorKind", "connectorDirection"})


def minimize_metadata(metadata: dict) -> dict:
    """One note's metadata minus every tenancy/session/routing identifier. See
    `EXCLUDED_METADATA_KEYS`."""
    return {k: v for k, v in (metadata or {}).items() if k not in EXCLUDED_METADATA_KEYS}


#: Lineage kinds whose `detail` can name member NODE IDS (`{src}:{sid}:{min}-{max}#k`, so a
#: session id per name). `evolved` names gained/lost ids directly. `born` normally includes a
#: summary excerpt, but the engine deliberately falls back to the core node id when its text is
#: unavailable. Their detail is redundant with the engram block and is dropped by BOTH
#: projections; the member span is kept. See `llm_answerer._format_changelog` and
#: `recall_content._lineage_block`.
LINEAGE_KINDS_WITH_MEMBER_IDS = frozenset({"born", "evolved"})


def lineage_span(event: dict) -> str:
    """One lineage event's membership span, as ` (a->b members)`, or `""` when it has none.

    Both halves of the pair matter: an event with only `members_after` is not a delta and
    printing one would invent the other side.
    """
    before, after = event.get("members_before"), event.get("members_after")
    if before is None or after is None:
        return ""
    return f" ({before}->{after} members)"


def lineage_detail(event: dict) -> str:
    """One lineage event's engine prose, or `""` for the kinds whose detail can name member
    node ids (`LINEAGE_KINDS_WITH_MEMBER_IDS`).

    Dropped rather than sanitized: a node id is `{src}:{sid}:{min}-{max}#k`, so recognizing
    every id shape inside free prose is the wrong problem to take on, and for these two kinds
    the detail repeats what the engram block and the span already say.
    """
    if str(event.get("kind", "?")) in LINEAGE_KINDS_WITH_MEMBER_IDS:
        return ""
    return str(event.get("detail", ""))


#: Sorts before every real timestamp, and is only ever compared against itself -- the leading
#: `unparseable` flag in `node_ts_key` segregates the two groups before this is reached.
_TS_UNPARSEABLE = datetime.min.replace(tzinfo=timezone.utc)


def node_ts_key(node: "ExperienceNodeFields") -> Tuple[bool, datetime, str]:
    """Sort notes chronologically by parsed timestamp with undated entries last."""
    raw = str(node.timestamp or "")
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return (True, _TS_UNPARSEABLE, node.node_id)
    return (False, dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc), node.node_id)


def latest_observation_at(nodes: Sequence["ExperienceNodeFields"]) -> Optional[datetime]:
    """The latest instant any of `nodes` was observed, normalized to UTC, or `None`.

    The INSTANT, not a rendering of it: `reference_date_of` formats it as the answerer's prose
    `Month DD, YYYY`, and `recall_content.content_meta` as an ISO `YYYY-MM-DD` for a client that
    has to parse it. Two spellings of one date is fine; two derivations of it are not -- a
    context-mode response and the prompt built from the same envelope could then disagree about
    where the memory ends, which is the one thing this value exists to pin.

    Nodes whose timestamp does not parse sort last in `node_ts_key` and are skipped for the
    reason given there: an unparseable stamp must not be able to define the reference instant.
    """
    latest = None
    for n in nodes:
        unparseable, dt, _ = node_ts_key(n)
        if unparseable:
            continue
        if latest is None or dt > latest:
            latest = dt
    return None if latest is None else latest.astimezone(timezone.utc)


def zone_of(name: Optional[str]):
    """The ``tzinfo`` an IANA zone name names, UTC for ``None``. The asker's zone is
    whose calendar a reference DATE is: the instant is the same everywhere, the date is not."""
    if not name:
        return timezone.utc
    from zoneinfo import ZoneInfo
    return ZoneInfo(name)


def reference_date_of(nodes: Sequence["ExperienceNodeFields"],
                      tz_name: Optional[str] = None) -> str:
    """Latest observation date among `nodes`, as `Month DD, YYYY` -- the answerer's "now", in the
    asker's zone ``tz_name`` (UTC when ``None``).

    Derived from the engram's own members rather than from the wall clock, so it cannot disagree
    with the timestamps the renderer prints, and so a scope whose memory ends months ago grounds
    relative dates against the memory rather than against today. Nodes whose timestamp does not
    parse sort last in `node_ts_key` and are skipped here for the same reason: an unparseable
    stamp must not be able to define the reference instant.

    NORMALIZED to UTC before it is formatted. The comparison is between instants and is already
    offset-correct, but the winner's *calendar date* is not: `2026-05-01T18:00:00-08:00` is the
    later instant than `2026-05-02T00:30:00Z` and would print as "May 01" while the note sorted
    before it prints a `2026-05-02` header — a reference date visibly older than the context it
    is meant to bound. Same reason `node_ts_key` parses instead of sorting strings: timestamps
    arrive verbatim from arbitrary producers, so mixed offsets are an input, not a hypothetical.

    Returns "" when nothing parses, and the renderer then omits the temporal block entirely
    rather than grounding the model against a date that was guessed.
    """
    latest = latest_observation_at(nodes)
    if latest is None:
        return ""
    return latest.astimezone(zone_of(tz_name)).strftime("%B %d, %Y")


@dataclass
class EngramFields:
    """Fields belonging to the matched engram and its history."""

    engram_id: str
    born_t: str
    summary: str
    memory_class: str
    changelog: List[dict] = field(default_factory=list)          # ledger-only; see module docstring
    strength_history: List[list] = field(default_factory=list)   # ledger-only; see module docstring
    contradiction: bool = False
    quality_verdict: str = ""


@dataclass
class ExperienceNodeFields:
    """Fields belonging to one supporting node."""

    node_id: str
    text: str
    timestamp: str
    members: List[str] = field(default_factory=list)
    frame: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


LINEAGE_CAP = 20


@dataclass
class ContextEnvelope:
    """Everything S1–S4 resolved for one query, ready to hand to an `Answerer` (S6).

    `experience_nodes` is the evidence set. When `evidence.bound_envelope` has bounded it, the
    last three fields say so: how many members the engram has, whether some were left out, and
    the estimated tokens the kept set costs in the projection that bounded it. An unbounded
    envelope leaves them at their defaults, which `members_total` reads as "all of them"."""

    query: str
    matched_node_id: str
    match_score: float
    engram: Optional[EngramFields]
    experience_nodes: List[ExperienceNodeFields] = field(default_factory=list)
    total_members: Optional[int] = None
    truncated: bool = False
    estimated_tokens: Optional[int] = None
    # Actual retrieval-method output, never a calibrated confidence probability.
    retrieval_score: Optional[dict] = None
    window: Optional[dict] = None
    #: The asker's IANA zone, ``None`` for UTC: the zone each projection's reference date is in.
    timezone: Optional[str] = None

    @property
    def members_total(self) -> int:
        """The engram's member count: `total_members` when bounded, else the notes held."""
        return len(self.experience_nodes) if self.total_members is None else self.total_members


def build_context_envelope(query: str, matched_node_id: str, match_score: float,
                           engram_record: Optional[dict], changelog: List[dict],
                           strength_history: List[list],
                           experience_node_records: List[dict]) -> ContextEnvelope:
    # `ng_engine.engram._engram_summary` falls back to `core_id` when that member's text is
    # unavailable. The serving record still carries both fields even when the node has since
    # been retracted, so remove the structural/session-bearing fallback here, before S6 receives
    # the exact public envelope field list (which intentionally does not include `core_id`).
    engram = None
    if engram_record is not None:
        summary = engram_record["summary"]
        if engram_record.get("core_id") and summary == engram_record["core_id"]:
            summary = "(unavailable)"
        engram = EngramFields(
            engram_id=engram_record.get("public_id") or engram_record["engram_id"],
            born_t=engram_record["born_t"],
            summary=summary,
            memory_class=engram_record["memory_class"],
            changelog=changelog,
            strength_history=strength_history,
            contradiction=bool(engram_record.get("contradiction", False)),
            quality_verdict=engram_record.get("quality_verdict", ""),
        )
    nodes = [ExperienceNodeFields(
        node_id=n["node_id"], text=n["text"], timestamp=n["timestamp"],
        members=list(n.get("members") or []),
        frame=dict(n.get("frame") or {}),
        metadata=dict(n.get("metadata") or {}),
    ) for n in experience_node_records]
    return ContextEnvelope(query=query, matched_node_id=matched_node_id,
                           match_score=match_score, engram=engram, experience_nodes=nodes)
