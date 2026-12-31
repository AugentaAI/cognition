"""NG — engrams with LINEAGE identity: units of knowledge that persist, evolve, and die on record.

An ENGRAM is the t-class unit of knowledge synthesized from a membrane. Because NG is
dynamical (membranes shift as bonds strengthen, decay, and break), engram identity cannot be
a content hash — any membership change would mint a new id and a forgetting event would read
as a death + unrelated birth. Instead each engram gets a LINEAGE ANCHOR: a stable id minted
at birth, carried forward across consolidations by best-overlap matching, with every change
recorded in a changelog. The ledger answers, at any time: which engrams exist, how strong,
since when, what happened to them, and why.

Reconciliation (each consolidation epoch): membranes are matched to living engrams by
Jaccard overlap of member ids (greedy, best-first, deterministic tie-breaks; only pairs that share
a member are scored, since no other pair can clear the threshold). Matched ⇒ the
engram CONTINUES (evolving if membership changed); unmatched membranes of sufficient size ⇒
a new engram is BORN; unmatched engrams ⇒ FORGOTTEN (status flips; the record and changelog
are kept — forgetting is inaccessibility, not destruction).

The default summary uses the membrane core’s verbatim text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from ._util import jaccard as _jaccard, num_suffix as _id_num, overlapping_pairs as _overlapping_pairs
from .contract import iso
from .interpret import LineageProfile
from .membrane import Membrane, MembraneSet
from .synthesize import compose_summary as _compose_summary

WEAKENED_FRACTION = 0.5      # an engram is 'weakened' below this fraction of its peak strength

#: Generate reconciliation candidates from an inverted member index instead of scoring every
#: (membrane, living engram) pair. False restores the full Cartesian product.
#: See `_util.overlapping_pairs` for the equivalent indexed approach.
RECONCILE_INDEX = True


def _all_pairs(eligible: List[Membrane], living: List["Engram"]) -> List[Tuple[float, int, str]]:
    """Score all pairs as a reference and for non-positive thresholds, where a pair
    with no shared member can match."""
    return [(_jaccard(m.member_ids, e.member_ids), m.index, e.engram_id)
            for m in eligible for e in living]


@dataclass
class Engram:
    engram_id: str
    born_t: datetime
    member_ids: List[str]
    summary: str
    core_id: str
    memory_class: str = "semantic"
    status: str = "active"                 # active | weakened | forgotten
    permeability: float = 1.0
    strength: float = 0.0
    peak_strength: float = 0.0
    heat: float = 0.0
    quality: float = 0.0                   # label-free quality score (quality.py); 0 unless scored
    quality_verdict: str = ""              # "good" | "weak" | "junk" | "" (unscored)
    #: How this summary was produced: "llm" | "extractive" | "" (the prose layer did not run) |
    #: "pending" (LLM prose asked for and not yet written; `summary` is extractive).
    prose_source: str = ""
    #: v2 prose only. Display-layer companions to `summary`, deliberately ABSENT from
    #: `_engram_to_dict` (like prose_source) so they never enter the snapshot or the digest.
    prospective: str = ""                  # "<trigger> -> <next action>" — a SUGGESTION, ungated
    prose_confidence: str = ""             # "high" | "medium" | "low" — the model's self-report
    #: What the prose was written FROM (`llm.LlmSummarizer.prose_key`): the next pass
    #: reuses this engram's LLM summary while the key is unchanged. Display layer, so it is absent
    #: from `_engram_to_dict` like the fields above.
    prose_key: str = ""
    #: What this engram's LLM summary was written from (`llm.LlmSummarizer.prose_basis`), kept so
    #: a later pass reuses the summary across a minor membership change. An engram that took an
    #: earlier summary carries that summary's basis, not its own. Display layer, like the above.
    prose_basis: Optional[dict] = None
    contradiction: bool = False           # members carry conflicting polarity/outcome (flagged)
    contradiction_reason: str = ""
    contradiction_split: List[List[str]] = field(default_factory=list)  # the conflicting positions
    strength_history: List[Tuple[str, float]] = field(default_factory=list)
    changelog: List[LineageProfile] = field(default_factory=list)

    def log(self, t: datetime, kind: str, detail: str, before: int, after: int) -> LineageProfile:
        ev = LineageProfile(t=iso(t), engram_id=self.engram_id, kind=kind, detail=detail,
                            members_before=before, members_after=after,
                            strength=round(self.strength, 3))
        self.changelog.append(ev)
        return ev

    def size_str(self) -> str:
        n = len(self.member_ids)
        return f"{n} exp-node{'s' if n != 1 else ''}"


class EngramLedger:
    """The book of engrams: every engram ever born, active or forgotten."""

    def __init__(self, jaccard_match: float = 0.3, min_membrane_size: int = 2):
        if not (0.0 < jaccard_match <= 1.0):
            raise ValueError("jaccard_match must lie in (0, 1]")
        if int(min_membrane_size) < 1:
            raise ValueError("min_membrane_size must be >= 1")
        self.jaccard_match = float(jaccard_match)
        self.min_membrane_size = int(min_membrane_size)
        self.engrams: Dict[str, Engram] = {}
        self._counter = 0

    # ------------------------------------------------------------------ views
    def living(self) -> List[Engram]:
        return [e for e in self.engrams.values() if e.status != "forgotten"]

    def get(self, engram_id: str) -> Optional[Engram]:
        return self.engrams.get(engram_id)

    # ------------------------------------------------------------------ reconciliation
    def reconcile(self, mset: MembraneSet, t: datetime,
                  heat_by_membrane: Optional[Dict[int, float]] = None,
                  class_of_node: Optional[Dict[str, str]] = None,
                  text_of_node: Optional[Dict[str, str]] = None,
                  terminal_of_node: Optional[Dict[str, str]] = None,
                  posterior_of_node: Optional[Dict[str, Dict[str, float]]] = None,
                  weight_of_node: Optional[Dict[str, float]] = None,
                  compose_summaries: bool = False
                  ) -> Tuple[Dict[int, str], List[LineageProfile]]:
        """Match this epoch's membranes to living engrams; update the ledger.
        Returns (membrane_index -> engram_id, lineage events).

        Typing: if `posterior_of_node` is given (already label-propagated upstream), the
        engram's class is the argmax of the salience-weighted sum of member posteriors — the hot
        core decides, not a headcount vote — else the legacy majority vote (back-compat).
        Summary: if `compose_summaries`, the summary is composed from the top informative,
        non-trivial members (still extractive) instead of the single core medoid."""
        events: List[LineageProfile] = []
        eligible = [m for m in mset.membranes if m.size >= self.min_membrane_size]
        living = self.living()

        # Greedy best-overlap matching: consider the (membrane, engram) pairs by descending
        # Jaccard; deterministic tie-breaks by (membrane index, engram id). Only pairs that share
        # a member can clear a threshold above 0, so the inverted index generates exactly the
        # pairs the loop below can accept (see RECONCILE_INDEX); the sort is unchanged.
        if RECONCILE_INDEX and self.jaccard_match > 0.0:
            candidates = [(j, eligible[i].index, living[k].engram_id) for j, i, k in
                          _overlapping_pairs([m.member_ids for m in eligible],
                                             [e.member_ids for e in living])]
        else:
            candidates = _all_pairs(eligible, living)
        pairs = sorted(candidates, key=lambda p: (-p[0], p[1], p[2]))
        matched_m: Dict[int, str] = {}
        matched_e: set = set()
        for j, m_idx, e_id in pairs:
            if j < self.jaccard_match:
                break
            if m_idx in matched_m or e_id in matched_e:
                continue
            matched_m[m_idx] = e_id
            matched_e.add(e_id)

        by_index = {m.index: m for m in eligible}

        # 1) continuations / evolutions
        for m_idx, e_id in sorted(matched_m.items()):
            m = by_index[m_idx]
            e = self.engrams[e_id]
            before = len(e.member_ids)
            gained = sorted(set(m.member_ids) - set(e.member_ids))
            lost = sorted(set(e.member_ids) - set(m.member_ids))
            e.member_ids = list(m.member_ids)
            e.core_id = m.core_id
            e.summary = _engram_summary(m.member_ids, m.core_id, text_of_node,
                                        weight_of_node, compose_summaries) or e.summary
            e.permeability = m.permeability
            e.strength = m.strength
            e.peak_strength = max(e.peak_strength, m.strength)
            e.heat = (heat_by_membrane or {}).get(m.index, 0.0)
            e.memory_class = _typed_memory_class(m.member_ids, class_of_node, terminal_of_node,
                                                 posterior_of_node, weight_of_node)
            e.strength_history.append((iso(t), round(e.strength, 3)))
            if gained or lost:
                detail = []
                if gained:
                    detail.append(f"gained {', '.join(gained[:3])}"
                                  + (f" (+{len(gained)-3})" if len(gained) > 3 else ""))
                if lost:
                    detail.append(f"lost {', '.join(lost[:3])}"
                                  + (f" (+{len(lost)-3})" if len(lost) > 3 else ""))
                events.append(e.log(t, "evolved", "; ".join(detail), before, len(e.member_ids)))
            # weakened? (relative to its own peak — emergent, content-driven)
            if (e.status == "active" and e.peak_strength > 0
                    and e.strength < WEAKENED_FRACTION * e.peak_strength):
                e.status = "weakened"
                events.append(e.log(t, "weakened",
                                    f"strength {e.strength:.1f} fell below "
                                    f"{int(100*WEAKENED_FRACTION)}% of peak {e.peak_strength:.1f}",
                                    len(e.member_ids), len(e.member_ids)))
            elif e.status == "weakened" and e.strength >= WEAKENED_FRACTION * e.peak_strength:
                e.status = "active"
                events.append(e.log(t, "recovered",
                                    f"strength back to {e.strength:.1f}",
                                    len(e.member_ids), len(e.member_ids)))

        # 2) births
        for m in eligible:
            if m.index in matched_m:
                continue
            self._counter += 1
            e = Engram(engram_id=f"e{self._counter:03d}", born_t=t,
                       member_ids=list(m.member_ids),
                       summary=(_engram_summary(m.member_ids, m.core_id, text_of_node,
                                                weight_of_node, compose_summaries) or m.core_id),
                       core_id=m.core_id, permeability=m.permeability, strength=m.strength,
                       peak_strength=m.strength,
                       heat=(heat_by_membrane or {}).get(m.index, 0.0),
                       memory_class=_typed_memory_class(m.member_ids, class_of_node, terminal_of_node,
                                                        posterior_of_node, weight_of_node))
            e.strength_history.append((iso(t), round(e.strength, 3)))
            self.engrams[e.engram_id] = e
            matched_m[m.index] = e.engram_id
            events.append(e.log(t, "born",
                                f"{e.size_str()} · class {e.memory_class} · "
                                f"permeability {e.permeability:.2f} · “{e.summary[:60]}”",
                                0, len(e.member_ids)))

        # 3) forgettings: living engrams no membrane claimed this epoch
        for e in living:
            if e.engram_id not in matched_e:
                before = len(e.member_ids)
                e.status = "forgotten"
                e.strength = 0.0
                e.strength_history.append((iso(t), 0.0))
                events.append(e.log(t, "forgotten",
                                    "its membrane dissolved (support decayed below the "
                                    "minimum); record retained", before, 0))
        return matched_m, events

    def forgetting_curves(self) -> Dict[str, List[Tuple[str, float]]]:
        """engram_id -> [(t, strength)]: the interpretable decay/consolidation trajectories.
        Sorted by BIRTH ORDER (numeric), not lexically — 'e1000' sorts before 'e999' as a
        string, which would scramble the trajectories past the 999th birth."""
        return {e_id: list(self.engrams[e_id].strength_history)
                for e_id in sorted(self.engrams, key=_id_num)}


def _majority_class(member_ids: List[str], class_of_node: Optional[Dict[str, str]]) -> str:
    """Majority vote of member classes, breaking ties in favor of procedural labels."""
    if not class_of_node:
        return "semantic"
    counts: Dict[str, int] = {}
    for nid in member_ids:
        c = class_of_node.get(nid, "semantic")
        counts[c] = counts.get(c, 0) + 1
    order = ("procedural", "prospective", "episodic", "semantic")
    best = max(counts, key=lambda c: (counts[c], -order.index(c) if c in order else -99))
    non_sem = sum(v for k, v in counts.items() if k != "semantic")
    if best != "semantic" and counts[best] >= max(1, len(member_ids) / 3.0):
        return best
    return "semantic" if non_sem < len(member_ids) / 3.0 else best


def _dominant_terminal(member_ids: List[str], terminal_of: Optional[Dict[str, str]]) -> str:
    """Majority non-empty terminal state over an engram's members ('' = unknown, ignored)."""
    if not terminal_of:
        return ""
    counts: Dict[str, int] = {}
    for nid in member_ids:
        tstate = terminal_of.get(nid, "")
        if tstate:
            counts[tstate] = counts.get(tstate, 0) + 1
    return max(counts, key=counts.get) if counts else ""


def _route_by_terminal(base_class: str, terminal: str) -> str:
    """Yield-matrix terminal routing: the engram a trajectory yields
    depends on how it ENDED. A procedural 'how-to' must NOT be minted from a run that did not
    succeed — a failed attempt is a forward caution (prospective), an abandoned one a bare event
    (episodic). Only the clearly-justified procedural cases are routed; everything else is left
    as the majority vote, so the rule is conservative and auditable."""
    if base_class == "procedural":
        if terminal == "failed":
            return "prospective"     # "this approach did not work" — a forward commitment, not a recipe
        if terminal == "abandoned":
            return "episodic"        # an incomplete attempt is a recorded event, not a procedure
    return base_class


_CLASSES = ("semantic", "procedural", "episodic", "prospective")


def _posterior_class(member_ids: List[str],
                     posterior_of_node: Dict[str, Dict[str, float]],
                     weight_of_node: Optional[Dict[str, float]]) -> str:
    """Engram base class = argmax of the SALIENCE-WEIGHTED sum of member posteriors. The hot
    core (high weight) drives the type, so a membrane whose core is procedural is not out-voted by
    a crowd of peripheral explanatory nodes. Weight defaults to uniform when none is supplied.
    Ties break procedural > prospective > episodic > semantic (matches _majority_class's intent)."""
    agg: Dict[str, float] = {c: 0.0 for c in _CLASSES}
    for nid in member_ids:
        post = posterior_of_node.get(nid)
        if not post:
            continue
        w = 1.0 + float((weight_of_node or {}).get(nid, 0.0))     # salience floor of 1 (presence)
        for c in _CLASSES:
            agg[c] += w * float(post.get(c, 0.0))
    if sum(agg.values()) <= 0:
        return "semantic"
    order = {"procedural": 3, "prospective": 2, "episodic": 1, "semantic": 0}
    return max(_CLASSES, key=lambda c: (agg[c], order[c]))


def _typed_memory_class(member_ids: List[str], class_of_node: Optional[Dict[str, str]],
                        terminal_of_node: Optional[Dict[str, str]],
                        posterior_of_node: Optional[Dict[str, Dict[str, float]]] = None,
                        weight_of_node: Optional[Dict[str, float]] = None) -> str:
    """Engram memory class: the base class (salience-weighted posterior aggregation when posteriors
    are supplied, else the legacy majority vote), then terminal-state re-routing when terminal
    telemetry is present. Posteriors absent AND terminal absent => byte-identical to the old path."""
    if posterior_of_node:
        base = _posterior_class(member_ids, posterior_of_node, weight_of_node)
    else:
        base = _majority_class(member_ids, class_of_node)
    if not terminal_of_node:
        return base
    return _route_by_terminal(base, _dominant_terminal(member_ids, terminal_of_node))


def _engram_summary(member_ids: List[str], core_id: str,
                    text_of_node: Optional[Dict[str, str]],
                    weight_of_node: Optional[Dict[str, float]],
                    compose: bool) -> str:
    """The engram summary. Composed extractive summary (top informative, non-trivial members)
    when `compose` is set, else the legacy single-core medoid text (back-compatible)."""
    text_of = text_of_node or {}
    if compose:
        return _compose_summary(member_ids, core_id, text_of, weight_of_node)
    return text_of.get(core_id, core_id)
