"""Select evidence once for both the prompt and structured output.

Keep the matched note, then recent notes, then other notes ranked by
similarity to the query, with unscored members last. Within one engram
all members have the same centroid term, so their dot products against
the query determine their order. Skip oversized notes without excluding
shorter ones later in the ranking. Raise EvidenceOverBudget if even the
matched note and fixed blocks do not fit."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Iterable, List, Optional, Sequence

from .envelope import ContextEnvelope, ExperienceNodeFields, node_ts_key

#: How many of the newest notes are considered right after the matched one.
DEFAULT_RECENT = 5


class EvidenceOverBudget(ValueError):
    """The smallest evidence set -- the fixed blocks plus the matched note -- does not fit the
    budget. Raised BEFORE any provider call, so no round trip is spent on a guaranteed refusal."""


@dataclass(frozen=True)
class EvidenceBudget:
    """How much evidence one projection can carry, and how it measures a note."""

    #: The total, in estimated tokens (`budget.estimate_tokens`).
    limit_tokens: int
    #: Estimated tokens one note costs in this projection.
    note_cost: Callable[[ExperienceNodeFields], int]
    #: Estimated tokens of everything that is not a note (engram block, lineage, the question).
    fixed_cost: Callable[[ContextEnvelope], int]
    recent_m: int = DEFAULT_RECENT
    #: An upper bound on the NUMBER of notes, applied together with the token limit.
    max_notes: Optional[int] = None


def priority_order(envelope: ContextEnvelope, ranked_ids: Optional[Sequence[str]],
                   recent_m: int = DEFAULT_RECENT) -> List[ExperienceNodeFields]:
    """Every member of `envelope`, in the order `bound_envelope` considers them (see the module
    docstring). `ranked_ids` is the search's ranking, best first; ids not in the envelope are
    ignored, and members missing from it come last in engram order."""
    members = list(envelope.experience_nodes)
    by_id = {n.node_id: n for n in members}
    order: List[ExperienceNodeFields] = []
    seen = set()

    def take(nodes: Iterable[ExperienceNodeFields]) -> None:
        for node in nodes:
            if node.node_id not in seen:
                seen.add(node.node_id)
                order.append(node)

    matched = by_id.get(envelope.matched_node_id)
    if matched is not None:
        take([matched])
    dated = [n for n in members if not node_ts_key(n)[0]]
    take(sorted(dated, key=node_ts_key, reverse=True)[:max(recent_m, 0)])
    take(by_id[i] for i in (ranked_ids or ()) if i in by_id)
    take(members)
    return order


def bound_envelope(envelope: ContextEnvelope, ranked_ids: Optional[Sequence[str]],
                   budget: EvidenceBudget) -> ContextEnvelope:
    """`envelope` with its notes cut to what `budget` can carry, chosen in `priority_order`.

    The result keeps the engram's member order for the notes it keeps (each projection sorts them
    itself) and records `total_members`, `truncated` and `estimated_tokens`, so a caller can say
    what was left out instead of inferring it.
    """
    order = priority_order(envelope, ranked_ids, budget.recent_m)
    total = len(envelope.experience_nodes)
    spent = budget.fixed_cost(envelope)
    kept = set()
    matched = order[0] if order and order[0].node_id == envelope.matched_node_id else None
    if matched is not None:
        spent += budget.note_cost(matched)
        if spent > budget.limit_tokens:
            raise EvidenceOverBudget(
                f"the matched note and the engram's fixed blocks need about {spent} tokens, "
                f"more than the {budget.limit_tokens}-token budget")
        kept.add(matched.node_id)
    elif spent > budget.limit_tokens:
        raise EvidenceOverBudget(
            f"the engram's fixed blocks need about {spent} tokens, more than the "
            f"{budget.limit_tokens}-token budget")
    for node in order:
        if node.node_id in kept:
            continue
        if budget.max_notes is not None and len(kept) >= budget.max_notes:
            break
        cost = budget.note_cost(node)
        if spent + cost <= budget.limit_tokens:
            kept.add(node.node_id)
            spent += cost
    notes = [n for n in envelope.experience_nodes if n.node_id in kept]
    return replace(envelope, experience_nodes=notes, total_members=total,
                   truncated=len(notes) < total, estimated_tokens=spent)
