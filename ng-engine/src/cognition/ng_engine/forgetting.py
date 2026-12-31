"""NG — structural forgetting: bonds break, exp-nodes detach, membranes dissolve.

Forgetting in NG is not deletion and not a designed schedule — it is what remains when
reinforcement stops:

  1. BOND BREAKAGE   a bond whose plasticity decayed below `phi_break` is removed
                     (plasticity.prune). Reheated bonds were Hebbian-reinforced and survive:
                     consolidation literally *is* resistance to forgetting.
  2. DETACHMENT      an exp-node with no surviving bonds — AND that had bonds before (a lone
                     founder awaiting company is not "forgotten") — detaches from the active
                     engram space into COLD STORAGE. It is kept verbatim, with a detachment
                     record, and can re-bond if a future recall or spark reaches it
                     (forgetting is inaccessibility, not destruction).
  3. DISSOLUTION     a membrane that shrinks below the minimum sustaining size no longer
                     synthesizes an engram; the ledger marks the engram FORGOTTEN
                     (engram.py). Engram strength 1/(φ+ε)·log1p(size) fell because its
                     *contents* left — weakness is emergent, not imposed.

The sweep returns a ForgettingProfile so every decayed bond and detached node is accounted
for, with the reason, in the chronicle.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from typing import Dict, List, Sequence, Set, Tuple

from .contract import ExpNode, iso
from .interpret import ForgettingProfile
from .plasticity import BondGraph


class ColdStorage:
    """Detached exp-nodes, kept whole. Each entry remembers when and why it detached."""

    def __init__(self):
        self.nodes: Dict[str, ExpNode] = {}
        self.records: Dict[str, dict] = {}

    def store(self, node: ExpNode, t: datetime, reason: str) -> None:
        self.nodes[node.node_id] = node
        self.records[node.node_id] = {"detached_at": iso(t), "reason": reason}

    def take(self, node_id: str) -> ExpNode:
        """Remove and return a cold node (rebirth path)."""
        node = self.nodes.pop(node_id)
        self.records.pop(node_id, None)
        return node

    def __contains__(self, node_id: str) -> bool:
        return node_id in self.nodes

    def __len__(self) -> int:
        return len(self.nodes)


def sweep(bonds: BondGraph, active_ids: Sequence[str], ever_bonded: Set[str],
          phi_break: float, t: datetime) -> Tuple[List[str], ForgettingProfile]:
    """One forgetting sweep: prune decayed bonds, then identify detachment candidates.

    Returns (node_ids_to_detach, profile). The caller (pipeline) owns the actual state
    surgery — removing heat/embedding rows and moving nodes to cold storage — so this
    function stays pure over the bond table.
    """
    if not (phi_break >= 0):          # catches NaN too (NaN < 0 is False → would slip through)
        raise ValueError("phi_break must be a nonnegative finite number")
    broken = bonds.prune(phi_break)
    # Detach only nodes that LOST bonds (ever_bonded) — never lone founders/outsiders that
    # simply haven't found company yet. Set comprehension dedups a repeated active_id so a
    # node can't be scheduled for detachment (and cold-stored) twice.
    isolated = bonds.isolated(active_ids)
    detach = sorted({i for i in isolated if i in ever_bonded})
    profile = ForgettingProfile(
        t=iso(t),
        bonds_broken=[asdict(b.profile()) for b in broken],
        nodes_detached=list(detach),
    )
    return detach, profile
