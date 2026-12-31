"""NG interpretability layer: every pipeline stage emits a typed, human-readable profile.

Interpretability is a first-class requirement of NG, not an afterthought: each mechanism
(bonding, membrane formation, heat diffusion, consolidation, forgetting, lineage) produces a
profile object with (a) the exact numbers the mechanism used and (b) a `describe()` rendering
a non-expert can read. The ordered list of profiles is the run's **chronicle** — a complete,
replayable account of why the engram space looks the way it does.

This module is pure data + rendering; it imports nothing from the rest of v3 (so every stage
can import it without cycles).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


def _fmt_ids(ids, cap: int = 4) -> str:
    ids = list(ids)
    head = ", ".join(str(i) for i in ids[:cap])
    return head + (f", … (+{len(ids) - cap})" if len(ids) > cap else "")


@dataclass
class NoveltyProfile:
    """Droplet-vs-spark decision for one incoming exp-node."""
    t: str
    node_id: str
    novelty: float                      # nu = 1 - max cosine similarity to active nodes
    threshold: float
    decision: str                       # "droplet" | "spark" | "founder"
    nearest_ids: List[str] = field(default_factory=list)
    nearest_sim: float = 0.0
    landing_membrane: Optional[int] = None
    heat_injected: float = 0.0
    stage: str = "novelty"

    def describe(self) -> str:
        if self.decision == "founder":
            return (f"[{self.t}] exp-node {self.node_id} is a FOUNDER — the engram space is empty; "
                    f"admitted with no bonds.")
        if self.decision == "droplet":
            return (f"[{self.t}] exp-node {self.node_id} adds no novelty (ν={self.novelty:.2f} < "
                    f"τ={self.threshold:.2f}; nearest: {_fmt_ids(self.nearest_ids)} at sim "
                    f"{self.nearest_sim:.2f}) → DROPLET: not admitted, but its arrival re-heats "
                    f"the region (+{self.heat_injected:.2f} heat near {self.nearest_ids[0] if self.nearest_ids else '?'}).")
        return (f"[{self.t}] exp-node {self.node_id} supplies novelty (ν={self.novelty:.2f} ≥ "
                f"τ={self.threshold:.2f}) → SPARK: admitted, bonded to "
                f"{_fmt_ids(self.nearest_ids)}, injecting {self.heat_injected:.2f} heat that will "
                f"diffuse across the membrane.")


@dataclass
class HeatEventProfile:
    """One activation (recall) event: where heat was injected and where it immediately sat."""
    t: str
    injected: Dict[str, float]          # node_id -> amount actually injected
    orphaned: List[str] = field(default_factory=list)  # ids that resolved to nothing
    reborn: List[str] = field(default_factory=list)    # cold nodes re-admitted by this recall
    total_heat_after: float = 0.0
    hottest_membrane: Optional[int] = None
    stage: str = "heat"

    def describe(self) -> str:
        inj = ", ".join(f"{k}(+{v:.2f})" for k, v in list(self.injected.items())[:4])
        s = f"[{self.t}] recall re-lives {inj or 'nothing'}"
        if self.reborn:
            s += f"; REBIRTH of cold node(s) {_fmt_ids(self.reborn)}"
        if self.orphaned:
            s += f"; {len(self.orphaned)} id(s) resolved to nothing (orphaned)"
        s += f". Total heat in the engram space: {self.total_heat_after:.2f}."
        return s


@dataclass
class BondProfile:
    """Snapshot of one exp-node bond (edge) at a point in time."""
    a_id: str
    b_id: str
    semantic: float                     # fixed semantic affinity (backbone)
    plasticity: float                   # phi in [0, phi_max]; 1.0 = as-born
    effective: float                    # semantic * plasticity — what diffusion actually sees
    born_t: str = ""
    last_reinforced_t: Optional[str] = None
    reinforcements: int = 0
    stage: str = "bond"

    def describe(self) -> str:
        state = ("consolidated" if self.plasticity > 1.5 else
                 "healthy" if self.plasticity >= 0.6 else "decaying")
        rein = (f"reinforced {self.reinforcements}× (last {self.last_reinforced_t})"
                if self.reinforcements else "never reinforced")
        return (f"bond {self.a_id}—{self.b_id}: semantic {self.semantic:.2f} × plasticity "
                f"{self.plasticity:.2f} → effective {self.effective:.2f} [{state}; {rein}]")


@dataclass
class MembraneProfile:
    """One membrane at a consolidation epoch."""
    t: str
    membrane_index: int
    engram_id: Optional[str]
    member_ids: List[str]
    permeability: float                 # φ(S): LOW = strong membrane
    strength: float                     # metastability 1/(perm+eps) * log1p(size)
    heat: float                         # heat mass currently trapped inside
    retention: Optional[float] = None   # fraction of a core impulse retained at the probe time;
    #                                     None unless the fold ran the probe (`retention_probe`)
    core_id: Optional[str] = None
    bridge_ids: List[str] = field(default_factory=list)
    class_mix: Dict[str, int] = field(default_factory=dict)
    stage: str = "membrane"

    def describe(self) -> str:
        wall = ("near-impermeable" if self.permeability < 0.25 else
                "strong" if self.permeability < 0.45 else "leaky")
        ret = f"; retains {100*self.retention:.0f}% of a core impulse at the probe time" if self.retention is not None else ""
        br = f"; bridges: {_fmt_ids(self.bridge_ids)}" if self.bridge_ids else ""
        return (f"[{self.t}] membrane #{self.membrane_index}"
                + (f" (engram {self.engram_id})" if self.engram_id else "")
                + f": {len(self.member_ids)} exp-nodes around core {self.core_id}; "
                f"permeability {self.permeability:.2f} ({wall} wall{ret}); "
                f"strength {self.strength:.1f}; heat {self.heat:.2f}{br}")


@dataclass
class ForgettingProfile:
    """One forgetting sweep: which bonds broke, which nodes detached, which engrams died."""
    t: str
    bonds_broken: List[Dict[str, Any]] = field(default_factory=list)   # rendered BondProfiles
    nodes_detached: List[str] = field(default_factory=list)            # moved to cold storage
    engrams_weakened: List[str] = field(default_factory=list)
    engrams_forgotten: List[str] = field(default_factory=list)
    stage: str = "forgetting"

    @property
    def quiet(self) -> bool:
        return not (self.bonds_broken or self.nodes_detached or
                    self.engrams_weakened or self.engrams_forgotten)

    def describe(self) -> str:
        if self.quiet:
            return f"[{self.t}] forgetting sweep: nothing decayed below threshold."
        parts = []
        if self.bonds_broken:
            pairs = _fmt_ids([f"{b['a_id']}—{b['b_id']}" for b in self.bonds_broken])
            parts.append(f"{len(self.bonds_broken)} bond(s) BROKE from neglect ({pairs})")
        if self.nodes_detached:
            parts.append(f"exp-node(s) {_fmt_ids(self.nodes_detached)} detached → cold storage "
                         f"(kept, not deleted; can re-bond on future recall)")
        if self.engrams_weakened:
            parts.append(f"engram(s) {_fmt_ids(self.engrams_weakened)} WEAKENED (lost support)")
        if self.engrams_forgotten:
            parts.append(f"engram(s) {_fmt_ids(self.engrams_forgotten)} FORGOTTEN "
                         f"(membrane below minimum size)")
        return f"[{self.t}] forgetting sweep: " + "; ".join(parts) + "."


@dataclass
class ConsolidationProfile:
    """One consolidation epoch: the spectral re-solve + membrane re-formation summary."""
    t: str
    n_active: int
    n_cold: int
    n_bonds: int
    n_membranes: int
    eigengap_at: Optional[int] = None
    mean_permeability: float = 0.0
    total_heat: float = 0.0
    membranes: List[MembraneProfile] = field(default_factory=list)
    stage: str = "consolidation"

    def describe(self) -> str:
        return (f"[{self.t}] CONSOLIDATION: {self.n_active} active exp-nodes "
                f"({self.n_cold} cold), {self.n_bonds} bonds → {self.n_membranes} membrane(s); "
                f"mean permeability {self.mean_permeability:.2f}; total heat {self.total_heat:.2f}.")


@dataclass
class LineageProfile:
    """One engram-ledger reconciliation event."""
    t: str
    engram_id: str
    kind: str                            # born|continued|evolved|weakened|forgotten|reborn
    detail: str = ""
    members_before: int = 0
    members_after: int = 0
    strength: float = 0.0
    stage: str = "lineage"

    def describe(self) -> str:
        arrow = (f" ({self.members_before}→{self.members_after} nodes)"
                 if self.members_before != self.members_after else "")
        return f"[{self.t}] engram {self.engram_id} {self.kind.upper()}{arrow}: {self.detail}"


class Chronicle:
    """The ordered, replayable account of everything the engram space did."""

    def __init__(self):
        self.entries: List[Any] = []

    def add(self, profile) -> None:
        self.entries.append(profile)

    def by_stage(self, stage: str) -> List[Any]:
        return [e for e in self.entries if getattr(e, "stage", None) == stage]

    def describe(self, stages: Optional[List[str]] = None, skip_quiet: bool = True) -> str:
        lines = []
        for e in self.entries:
            if stages and getattr(e, "stage", None) not in stages:
                continue
            if skip_quiet and getattr(e, "quiet", False):
                continue
            lines.append(e.describe())
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps([asdict(e) for e in self.entries], ensure_ascii=False, indent=1,
                          default=str)
