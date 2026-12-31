"""Project a context envelope into ordered content blocks.

Both supported formats expose the summary, selected evidence and lineage.
They share the prompt renderer's metadata filters. JSON preserves the original
text of every block. Callers building a prompt from it must delimit untrusted
text separately."""
from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Tuple

from .budget import estimate_tokens
from .envelope import (LINEAGE_CAP, ContextEnvelope, ExperienceNodeFields, is_question,
                       latest_observation_at, lineage_detail, lineage_span, minimize_metadata,
                       node_ts_key, zone_of)
from .evidence import EvidenceBudget, priority_order

CONTENT_V2 = "content-v2"
CONTENT_V3 = "content-v3"


class ContentNames(NamedTuple):
    """The three wire names a content version gives an engram member."""

    block: str       # the member block's `type`
    count: str        # the envelope field holding the engram's member total
    truncated: str    # the envelope field saying whether `content` holds fewer than that


CONTENT_NAMES: Dict[str, ContentNames] = {
    CONTENT_V2: ContentNames("note", "note_count", "notes_truncated"),
    CONTENT_V3: ContentNames("claim", "claim_count", "claims_truncated"),
}
CONTENT_VERSIONS: Tuple[str, ...] = tuple(CONTENT_NAMES)

DEFAULT_CONTENT_VERSION = CONTENT_V2

MAX_CONTENT_CLAIMS = 100


def content_names(version: str) -> ContentNames:
    """Return field names for a supported version or raise ValueError."""
    try:
        return CONTENT_NAMES[version]
    except KeyError:
        raise ValueError(f"unsupported content version {version!r}; "
                         f"supported: {', '.join(CONTENT_VERSIONS)}") from None


def context_budget(limit_tokens: int) -> EvidenceBudget:
    """How the context payload spends a budget: on the TEXT a client injects -- the engram
    summary and each claim's text -- because that is what reaches the client's model. The JSON
    around it (`frame`, `metadata`, lineage) rides along but is not what a caller pays for."""
    return EvidenceBudget(
        limit_tokens=limit_tokens,
        note_cost=lambda node: estimate_tokens(node.text),
        fixed_cost=lambda envelope: estimate_tokens(envelope.engram.summary)
        if envelope.engram is not None else 0,
        max_notes=MAX_CONTENT_CLAIMS)


def _claims_for_wire(
    envelope: ContextEnvelope,
) -> Tuple[List[ExperienceNodeFields], int, bool]:
    """The claims this projection emits, oldest first, plus the total and whether it capped.

    Sorted with `node_ts_key` -- PARSED, not lexicographic, and undated last -- so this order is
    the same one the renderer sorts into. Shared by `content_blocks` and `content_meta` so the
    reported counts and the reported reference date describe the claims actually sent rather
    than a set the caller never sees.

    Over the cap, the claims to KEEP are chosen through `evidence.priority_order` rather than by
    date alone, with recency as the ranking (this projection has no question vector to rank by --
    the search's ranking does not travel on the envelope). The one thing that buys is the one
    thing a date cut cannot promise: the MATCHED claim -- the member S2 actually picked, and the
    one `bound_envelope` guarantees it never drops -- stays in the payload even when it is not
    among the newest. An answer-mode envelope is bounded by tokens and not by count, so it
    reaches here routinely; a payload that had silently dropped the claim the answer was matched
    on would be the one omission a client cannot detect. Everything else is the previous selection exactly:
    newest dated first, undated filling what is left.
    """
    ordered = sorted(envelope.experience_nodes, key=node_ts_key)
    total = envelope.members_total
    if len(ordered) <= MAX_CONTENT_CLAIMS:
        return ordered, total, envelope.truncated or len(ordered) < total
    keep = {node.node_id for node
            in priority_order(envelope, None, recent_m=MAX_CONTENT_CLAIMS)[:MAX_CONTENT_CLAIMS]}
    return [node for node in ordered if node.node_id in keep], total, True


def _engram_block(envelope: ContextEnvelope) -> Dict[str, Any]:
    e = envelope.engram
    # `ng_engine.engram._engram_summary` falls back to `core_id` when that member's text is
    # unavailable, and a node id embeds the session id. `build_context_envelope` already
    # replaces the fallback it can see (the serving record's own `core_id`); this catches the
    # same fallback recognised the way the renderer recognises it -- the summary IS one of this
    # engram's member node ids -- which covers a record whose `core_id` field is absent.
    node_ids = frozenset(n.node_id for n in envelope.experience_nodes)
    summary = "(unavailable)" if e.summary in node_ids else e.summary
    return {
        "type": "engram",
        # `text` first in every block, and it is the summary prose: a client trimming to the
        # smallest useful rendering reads this and the claims' `text` and nothing else.
        "text": summary,
        "engram_id": e.engram_id,
        "memory_class": e.memory_class,
        "born_t": e.born_t,
        "contradiction": bool(e.contradiction),
        # `unscored` rather than an empty string, matching the renderer's own rendering of an
        # engram the quality pass has not reached.
        "quality_verdict": e.quality_verdict or "unscored",
    }


def _claim_block(node: ExperienceNodeFields, block_type: str) -> Dict[str, Any]:
    return {
        "type": block_type,
        "text": node.text,
        "timestamp": node.timestamp,
        # A claim that records a QUESTION somebody asked is not evidence that its answer is
        # true. The renderer marks it in the prompt; here it is a flag, so a client can decide
        # whether to show it at all. Dropping such claims silently would be worse: the fold
        # admitted them as members, so an engram whose members are mostly questions should read
        # that way rather than read as empty.
        "question": is_question(node),
        "frame": dict(node.frame or {}),
        "metadata": minimize_metadata(node.metadata),
    }


def _lineage_block(event: dict) -> Dict[str, Any]:
    kind = str(event.get("kind", "?"))
    detail = lineage_detail(event)
    span = lineage_span(event)
    before, after = event.get("members_before"), event.get("members_after")
    return {
        "type": "lineage",
        # The renderer's line minus its `[t]` prefix, which is a field here. Same span rule and
        # same dropped detail (`lineage_span` / `lineage_detail`), so what a client reads and
        # what a prompt says about this engram's history cannot diverge.
        "text": f"{kind.upper()}{span}" + (f": {detail}" if detail else ""),
        "t": event.get("t", "?"),
        "kind": kind,
        "members_before": before,
        "members_after": after,
    }


def content_blocks(envelope: ContextEnvelope,
                   version: str = DEFAULT_CONTENT_VERSION) -> List[Dict[str, Any]]:
    """Return the engram and selected claims as ordered JSON-compatible blocks."""
    names = content_names(version)
    claims, _total, _truncated = _claims_for_wire(envelope)
    blocks: List[Dict[str, Any]] = ([_engram_block(envelope)]
                                    if envelope.engram is not None else [])
    blocks.extend(_claim_block(n, names.block) for n in claims)
    if envelope.engram is not None:
        blocks.extend(_lineage_block(ev) for ev in (envelope.engram.changelog or [])[-LINEAGE_CAP:])
    return blocks


def content_meta(envelope: ContextEnvelope,
                 version: str = DEFAULT_CONTENT_VERSION) -> Dict[str, Any]:
    """The response's envelope-level facts: `reference_date`, `claim_count`, `claims_truncated`
    (`note_count`, `notes_truncated` under `content-v2`).

    `reference_date` is an ISO `YYYY-MM-DD` (or `None`), derived from the claims this projection
    actually EMITS rather than from every member the engram has. It is the edge of the context
    the client is holding -- the thing a client's own prompt would ground "recently" against --
    and a date newer than any claim in the payload would be an instruction the payload cannot
    support. Same derivation as the renderer's prose date (`envelope.latest_observation_at`),
    formatted for a parser instead of for a model.

    `claim_count` is the engram's member total, so `claims_truncated` says what was left out
    rather than leaving a client to infer it from a length equal to the cap.

    The date is the asker's (`envelope.timezone`, UTC when unset): the same instant is a
    different day in New York. `window`, only when the question named a time its
    claims were recorded in, is the envelope's own (`ContextEnvelope.window`): the interval,
    how much of it there is and how much the evidence shows, so a client can say "these are 96
    of the 868 claims recorded that day" instead of presenting them as the whole day.
    """
    names = content_names(version)
    claims, total, truncated = _claims_for_wire(envelope)
    latest = latest_observation_at(claims)
    meta = {
        "reference_date": (None if latest is None
                           else latest.astimezone(zone_of(envelope.timezone)).date().isoformat()),
        names.count: total,
        names.truncated: truncated,
    }
    if envelope.window is not None:
        meta["window"] = dict(envelope.window)
    return meta
