"""Reader protocols for the in-process query engine."""
from __future__ import annotations

from typing import Iterable, List, Optional, Protocol


class ExperienceNodeReader(Protocol):
    """Read records with node_id, text and embedding fields for one scope."""

    def read_all(self, scope: str) -> list[dict]: ...


class EngramProjectionReader(Protocol):
    """Read engrams and the corresponding membership and history."""

    def living_engram_ids(self, scope: str) -> list[str]: ...

    def member_node_ids(self, scope: str, engram_id: str) -> list[str]: ...

    def get_engram(self, scope: str, engram_id: str) -> dict | None: ...

    def is_living(self, engram: dict) -> bool: ...

    def ledger_data(self, scope: str, engram_id: str) -> tuple[list, list]:
        """Return the changelog and strength history in chronological order."""
        ...


def active_experience_nodes(scope: str, nodes: ExperienceNodeReader,
                            engrams: EngramProjectionReader,
                            engram_ids: Optional[List[str]] = None,
                            exclude_node_ids: Optional[Iterable[str]] = None) -> List[dict]:
    """The exp-node records currently backing a LIVING engram (`engram_ids`, defaulting to
    every living engram in `scope`) — S2's sim-ker candidate pool. Each record is tagged
    with its owning `engram_id` so a match resolves straight to S3 without a second lookup.

    `exclude_node_ids` drops nodes from the pool AND, downstream, from the envelope's
    `experience_nodes` — see `processor.resolve_envelope` for the one caller that needs it."""
    # `living_engram_ids` has ALREADY filtered to living engrams, so re-reading each one to
    # re-check `is_living` is a point read per engram, per query, for an answer we were just
    # given. It is only worth paying when the caller supplied `engram_ids` itself, since that
    # list is unvalidated and may name a forgotten (or vanished) engram.
    caller_supplied = engram_ids is not None
    excluded = set(exclude_node_ids or ())

    # Readers may offer a single consistent membership snapshot.
    batch = getattr(engrams, "living_members", None)
    if batch is not None:
        membership = batch(scope, engram_ids)
        # A caller-supplied list keeps the CALLER's order; otherwise the query's. `best_match`
        # breaks ties by position, so this is not free to change.
        order = engram_ids if engram_ids is not None else list(membership)
        by_id = {n["node_id"]: n for n in nodes.read_all(scope)}
        return [{**by_id[nid], "engram_id": eid}
                for eid in order
                for nid in membership.get(eid, ())
                if nid in by_id and nid not in excluded]

    # The fallback: one call per living engram, for a reader that cannot batch.
    if engram_ids is None:
        engram_ids = engrams.living_engram_ids(scope)
    by_id = {n["node_id"]: n for n in nodes.read_all(scope)}
    out: List[dict] = []
    for eid in engram_ids:
        if caller_supplied:
            engram = engrams.get_engram(scope, eid)
            if not engram or not engrams.is_living(engram):
                continue
        for nid in engrams.member_node_ids(scope, eid):
            node = by_id.get(nid)
            if node is not None and nid not in excluded:
                out.append({**node, "engram_id": eid})
    return out
