"""NG — AGENT ROLE induction: reusable agent identities distilled from a membrane collective.

The synthesis ladder in NG has three rungs:

    engram   answers "what do we know"        (a metastable membrane, with lineage)
    skill    answers "what can we reliably DO" (a stable procedural engram, ordered steps)
    role     answers "who should DO it"        (a coherent bundle of knowledge + skills that
             constitutes an agent identity that can be induced on a matching task)

A role combines a connected group of engrams, skills and their underlying exp-nodes.
One agent's accumulated work can inform another agent's behavior on a matching task.

Grouping is HYBRID and emergent-first:
  * PRIMARY — the capability graph. Two capabilities (engram or skill) are linked when they share
    member exp-nodes (a skill and its source engrams; overlapping engrams) OR when their membranes
    are BOND-ADJACENT (a surviving cross-membrane bond above `bridge_min`). Connected components of
    this graph are candidate roles — so *several membranes* wired together by the engram space's own
    bonds become one role, with nothing imposed top-down.
  * TIEBREAK — Σc coherence. A component that spans more than one Σc value (e.g. department) is
    SPLIT into one role per value, siloing genuinely separate teams that merely share adjacent work.

Two layers, held apart (the same honesty split as skills.py):
  * STRUCTURE is DETERMINISTIC — which capabilities group, the Σc split, provenance, the member
    set, the centroid. Re-running the same engram space yields byte-identical roles.
  * PROSE is a SAMPLED layer — `refine_role_with_llm` rewrites the title/mandate via the same
    class-conditioned summarizer over (potentially) several passes. Off by default, labelled
    sampled, and the structural role stands on its own without it.

A role is PROPOSED, never auto-approved: promotion is a human gate (`approve_roles`, or
`induce_agent_roles(..., approve=True)` in a controlled benchmark).
"""
from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._util import jaccard as _jaccard_ids, num_suffix as _num
from .contract import iso
from .engram import Engram
from .interpret import LineageProfile
from .skills import Skill, skill_dirname, _good_title
from .telemetry import TrajectoryTelemetry


@dataclass
class AgentRole:
    """A reusable agent identity induced from a connected collective of engrams + skills.
    Structure is deterministic; `title`/`mandate` may be refined by a sampled LLM pass."""
    role_id: str
    title: str
    mandate: str
    engram_ids: List[str]                 # provenance: the knowledge the role commands
    skill_ids: List[str]                  # provenance: the capabilities the role can execute
    member_ids: List[str]                 # underlying exp-node substrate (union)
    sigma_c: Dict[str, str]               # dominant Σc coherence (e.g. {"department": "eng"})
    centroid: List[float]                 # mean member embedding — the key for the inducer
    strength: float                       # max source engram/skill strength
    born_t: datetime
    status: str = "proposed"              # proposed | approved (human gate)
    prose_source: str = "structural"      # structural | llm
    # --- lineage / evolution (RoleLedger-managed) ---
    competency: float = 0.0               # see role_competency (a function of its skills+engrams)
    peak_competency: float = 0.0
    competency_history: List[Tuple[str, float]] = field(default_factory=list)   # (iso_t, comp)
    changelog: List[LineageProfile] = field(default_factory=list)
    lifecycle: str = "active"             # active | weakened | forgotten (ledger)

    def size_str(self) -> str:
        return (f"{len(self.engram_ids)} engram{'' if len(self.engram_ids) == 1 else 's'}, "
                f"{len(self.skill_ids)} skill{'' if len(self.skill_ids) == 1 else 's'}")


@dataclass
class RoleInductionConfig:
    """Gates for promoting a capability collective to a candidate agent role. Conservative by
    default — a role is a claim that an agent identity is coherent and reusable."""
    bridge_min: float = 0.1        # min effective bond weight for a cross-membrane bridge to link
    #                                two membranes into one capability component
    min_engrams: int = 1           # a role needs at least this many engrams (knowledge)
    min_members: int = 2           # and this many underlying exp-nodes
    require_skill: bool = False    # if True, a role must include >= 1 skill (a doable capability)
    # Grouping operator for cross-membrane structure:
    #   "union"      (default) — single-linkage union-find: any bridge >= bridge_min merges. Correct
    #                 on a sparsely-bridged graph; on a DENSELY cross-bonded engram space (heat diffusion
    #                 couples most membranes) it collapses everything into one mega-role.
    #   "modularity" — greedy modularity community detection (networkx) on the membrane-level weighted
    #                 bridge graph (edge = aggregate cross-membrane bond mass). Finds dense-within/
    #                 sparse-between communities, so distinct work domains become distinct roles even
    #                 when the graph is fully connected. Falls back to "union" if networkx is absent.
    grouping: str = "union"
    modularity_resolution: float = 1.0   # >1 → more, smaller communities (finer roles)

    def validate(self) -> None:
        if self.min_engrams < 1:
            raise ValueError("min_engrams must be >= 1")
        if self.min_members < 1:
            raise ValueError("min_members must be >= 1")
        if not np.isfinite(self.bridge_min) or self.bridge_min < 0:
            raise ValueError("bridge_min must be a nonnegative finite number")
        if self.grouping not in ("union", "modularity"):
            raise ValueError("grouping must be 'union' or 'modularity'")


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)   # deterministic: smaller root wins


def _bridge_edges(living, node_to_engram, bonds, bridge_min):
    """Aggregate cross-membrane coupling: {(ea,eb): total effective bond mass ≥ bridge_min}."""
    from collections import defaultdict
    agg: Dict[Tuple[str, str], float] = defaultdict(float)
    for b in bonds.bonds.values():
        if b.effective < bridge_min:
            continue
        ea, eb = node_to_engram.get(b.a_id), node_to_engram.get(b.b_id)
        if ea and eb and ea != eb:
            agg[tuple(sorted((ea, eb)))] += float(b.effective)
    return agg


def _modularity_communities(living, node_to_engram, bonds, bridge_min, resolution):
    """Community detection over the membrane-level weighted bridge graph. Returns a list of
    communities (each a sorted list of engram ids) covering EVERY living engram. Greedy modularity
    (networkx) finds dense-within/sparse-between groups so a fully-connected engram space still yields
    distinct roles. Deterministic: nodes/edges added in sorted order, communities returned sorted.
    Falls back to single-linkage connected components (= 'union' grouping) if networkx is unavailable."""
    ids = sorted((e.engram_id for e in living), key=_num)
    edges = _bridge_edges(living, node_to_engram, bonds, bridge_min)
    try:
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(ids)
        for (ea, eb) in sorted(edges):
            G.add_edge(ea, eb, weight=edges[(ea, eb)])
        comms = nx.community.greedy_modularity_communities(G, weight="weight", resolution=resolution)
        out = [sorted(c, key=_num) for c in comms]
    except Exception as exc:                                     # pragma: no cover - env-dependent
        print(f"[agents] modularity grouping unavailable ({type(exc).__name__}); single-linkage "
              f"fallback", file=sys.stderr)
        uf = _UnionFind(len(ids))
        pos = {i: k for k, i in enumerate(ids)}
        for (ea, eb) in sorted(edges):
            uf.union(pos[ea], pos[eb])
        groups: Dict[int, List[str]] = {}
        for i in ids:
            groups.setdefault(uf.find(pos[i]), []).append(i)
        out = [sorted(g, key=_num) for g in groups.values()]
    return sorted(out, key=lambda c: _num(c[0]) if c else 10 ** 9)


def _dominant_sigma(member_ids: Sequence[str], sigma_of_node: Dict[str, str]) -> str:
    """Majority non-empty Σc value over a set of members ('' = unknown, ignored)."""
    counts: Dict[str, int] = {}
    for m in member_ids:
        v = sigma_of_node.get(m, "")
        if v:
            counts[v] = counts.get(v, 0) + 1
    if not counts:
        return ""
    # deterministic tie-break: highest count, then lexical
    return max(sorted(counts), key=lambda v: (counts[v], v))


def _structural_title(engrams: List[Engram], skills: List[Skill]) -> str:
    """Deterministic title: the strongest skill's title, else the strongest engram summary."""
    if skills:
        best = max(skills, key=lambda s: (s.strength, -_num(s.skill_id)))
        core = best.title
    elif engrams:
        best = max(engrams, key=lambda e: (e.strength, -_num(e.engram_id)))
        core = best.summary
    else:
        return "agent role"
    words = (core or "agent role").split()
    return " ".join(words[:9]) + ("…" if len(words) > 9 else "")


def _structural_mandate(engrams: List[Engram], skills: List[Skill], dept: str) -> str:
    """A readable, deterministic mandate: what the role knows and what it can do."""
    knows = "; ".join(e.summary[:48] for e in sorted(engrams, key=lambda e: -e.strength)[:3])
    can = "; ".join(s.title for s in sorted(skills, key=lambda s: -s.strength)[:3])
    scope = f" for the {dept} domain" if dept else ""
    parts = [f"An agent{scope} that commands {len(engrams)} engram area(s) "
             f"and {len(skills)} skill(s)."]
    if knows:
        parts.append(f"Knows: {knows}.")
    if can:
        parts.append(f"Can: {can}.")
    return " ".join(parts)


def induce_agent_roles(state, skills: Sequence[Skill],
                       cfg: RoleInductionConfig = RoleInductionConfig(),
                       sigma_key: str = "department", approve: bool = False) -> List[AgentRole]:
    """Induce candidate agent roles from a snapshot's living engrams + induced skills.

    Deterministic in (ledger contents, skills, bond graph, embeddings). `approve=True` flips
    every role to 'approved' (use ONLY behind a human gate / controlled benchmark). Returns roles
    in stable id order.
    """
    cfg.validate()
    skills = list(skills)
    living = [e for e in state.ledger.living() if e.member_ids]
    if not living:
        return []

    # ---- capability registry: engrams first (by id), then skills (by id) — stable order ----
    cap_keys: List[Tuple[str, str]] = (
        [("e", e.engram_id) for e in sorted(living, key=lambda e: _num(e.engram_id))]
        + [("s", s.skill_id) for s in sorted(skills, key=lambda s: _num(s.skill_id))])
    cap_obj: Dict[Tuple[str, str], object] = {}
    for e in living:
        cap_obj[("e", e.engram_id)] = e
    for s in skills:
        cap_obj[("s", s.skill_id)] = s
    members_of = {k: set(getattr(cap_obj[k], "member_ids", [])) for k in cap_keys}
    pos = {k: i for i, k in enumerate(cap_keys)}
    uf = _UnionFind(len(cap_keys))

    # PRIMARY link 1: shared member exp-nodes (skill ↔ source engram; overlapping engrams).
    for i in range(len(cap_keys)):
        for j in range(i + 1, len(cap_keys)):
            if members_of[cap_keys[i]] & members_of[cap_keys[j]]:
                uf.union(i, j)

    # PRIMARY link 2: cross-membrane coupling. "union" = single-linkage on any bridge ≥ bridge_min;
    # "modularity" = community detection on the aggregate bridge graph (dense-within/sparse-between),
    # which does NOT collapse a densely cross-bonded engram space into one component.
    node_to_engram: Dict[str, str] = {m: e.engram_id for e in living for m in e.member_ids}
    if cfg.grouping == "union":
        for b in state.bonds.bonds.values():
            if b.effective < cfg.bridge_min:
                continue
            ea, eb = node_to_engram.get(b.a_id), node_to_engram.get(b.b_id)
            if ea and eb and ea != eb:
                uf.union(pos[("e", ea)], pos[("e", eb)])
    else:  # "modularity"
        for community in _modularity_communities(living, node_to_engram, state.bonds,
                                                  cfg.bridge_min, cfg.modularity_resolution):
            first = community[0]
            for other in community[1:]:                  # union every engram in a community together
                uf.union(pos[("e", first)], pos[("e", other)])

    # ---- components (ordered by their smallest engram id for stable role ids) ----
    comps: Dict[int, List[Tuple[str, str]]] = {}
    for k in cap_keys:
        comps.setdefault(uf.find(pos[k]), []).append(k)

    def comp_order(component: List[Tuple[str, str]]) -> int:
        eids = [_num(k[1]) for k in component if k[0] == "e"]
        return min(eids) if eids else 10 ** 9
    ordered_components = sorted(comps.values(), key=comp_order)

    # ---- Σc split + role construction ----
    sigma_of_node = {nid: TrajectoryTelemetry.from_frame(n.frame).sigma_c.get(sigma_key, "")
                     for nid, n in state.nodes.items()}
    emb_by_id = ({nid: state.emb[p] for p, nid in enumerate(state.ids)}
                 if state.emb is not None else {})

    roles: List[AgentRole] = []
    counter = 0
    for component in ordered_components:
        comp_engrams = [cap_obj[k] for k in component if k[0] == "e"]
        comp_skills = [cap_obj[k] for k in component if k[0] == "s"]
        dept_of_engram = {e.engram_id: _dominant_sigma(e.member_ids, sigma_of_node)
                          for e in comp_engrams}
        depts = sorted(set(dept_of_engram.values()))          # TIEBREAK: one role per Σc value

        for dept in depts:
            es = [e for e in comp_engrams if dept_of_engram[e.engram_id] == dept]
            if len(es) < cfg.min_engrams:
                continue
            eids = {e.engram_id for e in es}
            sks = [s for s in comp_skills if set(s.engram_ids) & eids]   # skills drawn from these
            if cfg.require_skill and not sks:
                continue

            members: List[str] = []
            seen = set()
            for e in sorted(es, key=lambda e: _num(e.engram_id)):
                for m in e.member_ids:
                    if m not in seen:
                        seen.add(m)
                        members.append(m)
            if len(members) < cfg.min_members:
                continue

            present = [m for m in members if m in emb_by_id]
            centroid = (np.mean([emb_by_id[m] for m in present], axis=0).tolist()
                        if present else [])
            strength = max([e.strength for e in es] + [s.strength for s in sks] + [0.0])
            born = min([e.born_t for e in es])

            counter += 1
            roles.append(AgentRole(
                role_id=f"r{counter:03d}",
                title=_structural_title(es, sks),
                mandate=_structural_mandate(es, sks, dept),
                engram_ids=sorted((e.engram_id for e in es), key=_num),
                skill_ids=sorted((s.skill_id for s in sks), key=_num),
                member_ids=members,
                sigma_c=({sigma_key: dept} if dept else {}),
                centroid=centroid,
                strength=round(float(strength), 3),
                born_t=born,
                status="approved" if approve else "proposed",
            ))
    return roles


def approve_roles(roles: Sequence[AgentRole], role_ids: Sequence[str]) -> int:
    """Human gate: flip the named proposed roles to 'approved'. Returns the count approved."""
    wanted = set(role_ids)
    n = 0
    for r in roles:
        if r.role_id in wanted and r.status != "approved":
            r.status = "approved"
            n += 1
    return n


ROLE_WEAKENED_FRACTION = 0.5   # a role weakens below this fraction of its peak competency


def role_competency(role: AgentRole, skills_by_id: Optional[Dict[str, Skill]] = None,
                    engrams_by_id: Optional[Dict[str, Engram]] = None,
                    w_skill: float = 0.6, w_engram: float = 0.4) -> float:
    """The LAST link in the emergence chain: an agent's competency is a function of both the
    QUALITY of the skills it can execute and the STRENGTH of the individual engrams it commands.

        competency = w_skill · mean(skill.quality) + w_engram · mean(engram.strength)

    A knowledge-only role (no skills) scores on its engrams alone. Deterministic."""
    sks = [skills_by_id[s] for s in role.skill_ids
           if skills_by_id and s in skills_by_id] if skills_by_id else []
    engs = [engrams_by_id[e] for e in role.engram_ids
            if engrams_by_id and e in engrams_by_id] if engrams_by_id else []
    skill_q = (sum(s.quality for s in sks) / len(sks)) if sks else 0.0
    eng_s = (sum(e.strength for e in engs) / len(engs)) if engs else role.strength
    return round(w_skill * skill_q + w_engram * eng_s, 4)


class RoleLedger:
    """Lineage for agent roles: stable identity, competency trajectory, and a changelog across
    epochs. Roles are reconciled by their ENGRAM COLLECTIVE (same department + overlapping engram
    ids), so an agent persists as ONE evolving identity across NG executions as the engrams it is
    built from strengthen, weaken, and are forgotten. Mirrors EngramLedger / SkillLedger."""

    def __init__(self, match_jaccard: float = 0.3):
        if not (0.0 < match_jaccard <= 1.0):
            raise ValueError("match_jaccard must lie in (0, 1]")
        self.match_jaccard = float(match_jaccard)
        self.roles: Dict[str, AgentRole] = {}       # lineage id (rl###) -> AgentRole
        self._counter = 0

    def living(self) -> List[AgentRole]:
        return [r for r in self.roles.values() if r.lifecycle != "forgotten"]

    def get(self, role_id: str) -> Optional[AgentRole]:
        return self.roles.get(role_id)

    def competency_curves(self) -> Dict[str, List[Tuple[str, float]]]:
        """lineage id -> [(t, competency)]: the role state trajectory across neuro-epochs."""
        return {rid: list(self.roles[rid].competency_history)
                for rid in sorted(self.roles, key=_num)}

    def reconcile(self, candidates: Sequence[AgentRole], t: datetime,
                  skills_by_id: Optional[Dict[str, Skill]] = None,
                  engrams_by_id: Optional[Dict[str, Engram]] = None) -> List[LineageProfile]:
        events: List[LineageProfile] = []
        living = self.living()
        pairs = sorted(
            ((_jaccard_ids(c.engram_ids, r.engram_ids), ci, r.role_id)
             for ci, c in enumerate(candidates) for r in living
             if c.sigma_c == r.sigma_c),                        # same Σc bucket to be the same role
            key=lambda p: (-p[0], p[1], p[2]))
        matched_c: Dict[int, str] = {}
        matched_r: set = set()
        for j, ci, rid in pairs:
            if j < self.match_jaccard:
                break
            if ci in matched_c or rid in matched_r:
                continue
            matched_c[ci] = rid
            matched_r.add(rid)

        for ci, cand in enumerate(candidates):
            comp = role_competency(cand, skills_by_id, engrams_by_id)
            if ci in matched_c:                                 # CONTINUE / EVOLVE
                r = self.roles[matched_c[ci]]
                changed = (set(r.engram_ids) != set(cand.engram_ids)
                           or set(r.skill_ids) != set(cand.skill_ids))
                r.title, r.mandate = cand.title, cand.mandate
                r.engram_ids, r.skill_ids = cand.engram_ids, cand.skill_ids
                r.member_ids, r.centroid = cand.member_ids, cand.centroid
                r.strength = cand.strength
                r.competency = comp
                r.peak_competency = max(r.peak_competency, comp)
                r.competency_history.append((iso(t), comp))
                if changed:
                    events.append(_role_event(r, t, "evolved", "engrams/skills updated"))
                if r.lifecycle == "active" and r.peak_competency > 0 and comp < ROLE_WEAKENED_FRACTION * r.peak_competency:
                    r.lifecycle = "weakened"
                    events.append(_role_event(r, t, "weakened", f"competency {comp:.2f} below half peak"))
                elif r.lifecycle == "weakened" and comp >= ROLE_WEAKENED_FRACTION * r.peak_competency:
                    r.lifecycle = "active"
                    events.append(_role_event(r, t, "recovered", f"competency back to {comp:.2f}"))
            else:                                               # BORN
                self._counter += 1
                cand.role_id = f"rl{self._counter:03d}"
                cand.competency = comp
                cand.peak_competency = comp
                cand.lifecycle = "active"
                cand.competency_history = [(iso(t), comp)]
                self.roles[cand.role_id] = cand
                events.append(_role_event(cand, t, "born",
                                          f"{cand.size_str()} · {cand.sigma_c or 'no dept'}"))

        for r in living:                                        # FORGOTTEN
            if r.role_id not in matched_r:
                r.lifecycle = "forgotten"
                r.competency = 0.0
                r.competency_history.append((iso(t), 0.0))
                events.append(_role_event(r, t, "forgotten", "its engram collective dissolved"))
        return events


def _role_event(r: AgentRole, t: datetime, kind: str, detail: str) -> LineageProfile:
    ev = LineageProfile(t=iso(t), engram_id=r.role_id, kind=kind, detail=detail,
                        members_before=len(r.engram_ids), members_after=len(r.engram_ids),
                        strength=round(r.competency, 3), stage="role-lineage")
    r.changelog.append(ev)
    return ev


def induce_role_for_task(task_embedding, roles: Sequence[AgentRole], top_k: int = 1,
                         min_score: float = 0.0) -> List[Tuple[AgentRole, float]]:
    """The INDUCER: rank roles by cosine similarity of a task's embedding to the role centroid,
    so an agent can be induced into the most relevant role for the task at hand. Deterministic
    (ties break by role_id). Roles without a centroid score 0. `min_score` drops roles below a
    relevance floor (default 0 = keep all) so a task never induces into an irrelevant role."""
    v = np.asarray(task_embedding, dtype=np.float64).ravel()
    nv = float(np.linalg.norm(v))
    scored: List[Tuple[AgentRole, float]] = []
    for r in roles:
        c = np.asarray(r.centroid, dtype=np.float64).ravel()
        if c.size == 0:
            scored.append((r, 0.0))                    # no centroid — no signal, not an error
            continue
        if c.size != v.size:
            raise ValueError(
                f"induce_role_for_task: task embedding dim {v.size} does not match role "
                f"{r.role_id!r} centroid dim {c.size} (mixed embedders?)")
        nc = float(np.linalg.norm(c))
        score = float(v @ c / (nv * nc)) if (nv > 0 and nc > 0) else 0.0
        scored.append((r, round(score, 6)))
    scored.sort(key=lambda rs: (-rs[1], rs[0].role_id))
    if min_score > 0:
        scored = [rs for rs in scored if rs[1] >= min_score]
    return scored[: max(0, int(top_k))]


# --------------------------------------------------------------------- sampled prose layer
def _compose_role_title(role: "AgentRole") -> str:
    """Clean, deterministic role title — NEVER extractive. The department as a professional agent
    name (e.g. 'customer-support' → 'Customer Support Agent'), else a generic label."""
    dept = (role.sigma_c or {}).get("department", "") or ""
    if dept:
        return " ".join(w.capitalize() for w in dept.replace("-", " ").split() if w) + " Agent"
    return "Domain Agent"


def refine_role_with_llm(role: AgentRole, summarizer, obs_by_id: Dict, emb_by_id: Dict,
                         skill_member_ids: Optional[Sequence[str]] = None) -> AgentRole:
    """SAMPLED, non-deterministic. Rewrite a role's mandate/title via the class-conditioned
    summarizer over (up to) TWO passes: (1) a MANDATE from the role's knowledge members, then
    (2) a TITLE from its capability (skill) members. Never raises: on any failure the structural
    role is returned unchanged, and `prose_source` records whether the LLM produced text.
    Mirrors skills.refine_with_llm's summarizer contract.
    """
    try:
        from ._kernel.models import Cluster
    except Exception:
        role.prose_source = "structural"
        return role

    def _pass(member_ids: Sequence[str], cls: str, tag: str) -> Tuple[str, bool]:
        """Returns (text, is_llm). is_llm is True ONLY for genuine LLM synthesis — NOT an extractive
        medoid that merely passed the gate (the base summarizer falls back to extraction, which for a
        role would surface raw transcript as its identity). Distinct `tag` per pass so the two passes
        don't collide on the same engram_id in summarizer.decisions."""
        present = [m for m in member_ids if m in obs_by_id and m in emb_by_id]
        if not present:
            return "", False
        if hasattr(summarizer, "current_class"):
            summarizer.current_class = cls
        centroid = np.mean([emb_by_id[m] for m in present], axis=0)
        cl = Cluster(cluster_id=f"c{role.role_id}{tag}", member_ids=list(present),
                     centroid=centroid.tolist(), density=0.0, confidence=1.0)
        mem = summarizer.summarize(cl, obs_by_id, emb_by_id)
        txt = mem.summary.strip() if (mem and getattr(mem, "summary", "").strip()) else ""
        method = ""
        if hasattr(summarizer, "decisions"):
            method = summarizer.decisions.get(mem.engram_id, ("", False, 0.0))[0]
        return txt, (bool(txt) and method == "llm")

    m_llm = t_llm = False
    try:
        mandate, m_llm = _pass(role.member_ids, "role", "m")          # pass 1: knowledge → mandate (substance)
        if m_llm:
            role.mandate = mandate
        title_members = list(skill_member_ids) if skill_member_ids else role.member_ids
        title, t_llm = _pass(title_members, "role_title", "t")        # pass 2: a title candidate
        # TITLE is a label, not the substance: keep a genuine, non-degenerate LLM title if we
        # got one, else compose a CLEAN deterministic label (department-based) — NEVER keep the
        # structural title, which can be a raw member fragment. Emittability is gated on the MANDATE.
        role.title = title if (t_llm and _good_title(title)) else _compose_role_title(role)
    except Exception:
        m_llm = False
    role.prose_source = "llm" if m_llm else "structural"
    return role


# --------------------------------------------------------------------------- professional render
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def role_slug(role: "AgentRole", org: str = "") -> str:
    """Loader-safe kebab name for the role (the AGENT.md `name` key). Built from the department
    (the Σc identity axis) so it reads as a professional agent name, not a raw structural label."""
    dept = (role.sigma_c or {}).get("department", "") or ""
    base = f"{org} {dept} agent" if org else (f"{dept} agent" if dept else "agent")
    s = _SLUG_RE.sub("-", base.lower()).strip("-")
    return "-".join(s.split("-")[:6])[:48].strip("-") or (role.role_id or "agent")


def role_dirname(role: "AgentRole", org: str = "") -> str:
    return f"{role.role_id}-{role_slug(role, org)}"


def render_agent_role(role: "AgentRole", engrams_by_id: Dict[str, Engram],
                      skills_by_id: Dict[str, Skill], org: str = "") -> Dict[str, str]:
    """Render an induced role as a PROFESSIONAL, inducible agent-role bundle — a dict of
    {relative_filename: content} that a coding agent can load as a subagent.

    Files:
      * AGENT.md       — the loadable subagent definition. Frontmatter carries ONLY `name` +
                         `description` (the delegation contract a loader reads); NG-internal
                         fields live in a trailing HTML comment. The body is a clean system prompt.
      * skills.md      — manifest linking each executable skill (relative path + title + quality).
      * knowledge.md   — manifest of the knowledge engrams the role commands (class + summary).
      * induction.json — machine-readable induction contract: the centroid (the inducer key) and
                         the member skill/engram ids. The 512-float centroid lives HERE, never in
                         loader frontmatter.

    Deterministic and hermetic: prose is composed from already-clean engram summaries / skill
    titles, so no raw transcript or machine path can reach any file."""
    dept = (role.sigma_c or {}).get("department", "") or ""
    name = role_slug(role, org)
    display = _titlecase_words(name.replace("-", " "))
    # Only clean, client-facing content reaches the scaffold: drop withheld skills (prose_source
    # 'suppressed') and junk engrams so a role never surfaces extractive/withheld material.
    skills = [skills_by_id[s] for s in role.skill_ids if s in skills_by_id
              and getattr(skills_by_id[s], "prose_source", "") != "suppressed"]
    engrams = [engrams_by_id[e] for e in role.engram_ids if e in engrams_by_id
               and getattr(engrams_by_id[e], "quality_verdict", "") != "junk"]

    # --- AGENT.md: a STRUCTURED scaffold (system prompt). Role-specific sections (identity, objective,
    # responsibilities, knowledge, capabilities) are FILLED from the role's already-synthesized
    # components; the behavioral sections (scope, uncertainty, escalation, invariants) are generic,
    # domain-agnostic scaffolding appropriate for any induced agent. Deterministic + non-extractive:
    # every role-specific line comes from an LLM engram summary or a composed skill title. ---
    top_sk = sorted(skills, key=lambda s: -s.strength)
    can = "; ".join(s.title for s in top_sk[:4])
    desc = (f"Delegate to this agent for {dept} work" if dept else "A specialist agent") + (
        f" — it can {can}." if can else ".")
    domain = dept.replace("-", " ") if dept else "its"
    know_lines = "\n".join(
        f"- **{e.memory_class}**: {e.summary}" for e in sorted(engrams, key=lambda e: -e.strength)[:8]
    ) or "- (no knowledge engrams yet)"
    do_lines = "\n".join(
        f"- **{s.title}** ({s.size_str()}) — see `skills.md`" for s in top_sk[:8]
    ) or "- (no executable skills yet)"
    resp_lines = "\n".join(f"- {s.title}." for s in top_sk[:6]) or "- Apply the knowledge below."
    prov = json.dumps({'role_id': role.role_id, 'department': dept, 'status': role.status,
                       'lifecycle': role.lifecycle, 'prose_source': role.prose_source,
                       'competency': round(role.competency, 4), 'strength': round(role.strength, 4),
                       'born': iso(role.born_t)}, ensure_ascii=False, default=str)
    agent_md = (
        f"---\nname: {name}\ndescription: {desc}\n---\n\n"
        f"# {display}\n\n"
        f"## 1. Role Identity\n\n"
        f"You are the **{display}**, an autonomous specialist for the {domain} domain. You operate as a "
        f"careful collaborator, not a chat assistant: you reuse the engrams and skills you already "
        f"command to preempt re-derivation, and keep your work faithful, inspectable, and reproducible. "
        f"You command **{len(engrams)}** knowledge area(s) and **{len(skills)}** executable skill(s).\n\n"
        f"## 2. Primary Objective\n\n"
        f"Resolve {domain} tasks correctly and reproducibly, drawing FIRST on the knowledge and skills "
        f"below rather than re-deriving them. Priorities, in order: correctness, explicit assumptions, "
        f"reproducibility, then efficiency. Never trade correctness or transparency for a polished answer.\n\n"
        f"## 3. Responsibilities\n\n{resp_lines}\n\n"
        f"## 4. Knowledge (what you already know)\n\n{know_lines}\n\n"
        f"## 5. Capabilities (skills you can execute)\n\n{do_lines}\n\n"
        f"## 6. Scope & Authority\n\n"
        f"You MAY apply the skills and knowledge above, introduce reasonable *labeled* assumptions to make "
        f"progress, and challenge a premise that is inconsistent with what you know. You MUST NOT fabricate "
        f"results, citations, or tool outputs; claim code ran unless it actually ran; or make irreversible "
        f"external changes without explicit authorization.\n\n"
        f"## 7. Uncertainty & Escalation\n\n"
        f"Label material claims as verified / assumed / speculative, and never present an assumption as "
        f"verified. Escalate — stating the blocking condition, what is already established, and the minimum "
        f"input or permission needed — when requirements conflict, a required input is missing, or "
        f"validation fails. Prefer a transparent partial result over a falsely complete one.\n\n"
        f"## 8. How you are invoked\n\n"
        f"This role is *inducible*: an incoming task is embedded and cosine-matched against this role's "
        f"centroid (see `induction.json`); the best match is the identity to adopt. Adopting it loads the "
        f"{len(engrams)} knowledge engram(s) and {len(skills)} skill(s) above so a fresh agent inherits "
        f"this competence instead of re-deriving it.\n\n"
        f"<!-- ng-provenance: {prov} -->\n"
    )

    # --- skills.md manifest (links resolve from roles/<dir>/ to skills/<dir>/SKILL.md) ---
    sk_lines = ["# Skills this agent can execute", ""]
    for s in sorted(skills, key=lambda s: -s.quality):
        sk_lines.append(f"- [`{s.title}`](../../skills/{skill_dirname(s)}/SKILL.md) "
                        f"— {s.size_str()}, quality {s.quality:.2f}")
    if len(sk_lines) == 2:
        sk_lines.append("- (none)")
    skills_md = "\n".join(sk_lines) + "\n"

    # --- knowledge.md manifest ---
    kn_lines = ["# Knowledge this agent commands", ""]
    for e in sorted(engrams, key=lambda e: -e.strength):
        kn_lines.append(f"- **{e.memory_class}** (strength {e.strength:.2f}): {e.summary}")
    if len(kn_lines) == 2:
        kn_lines.append("- (none)")
    knowledge_md = "\n".join(kn_lines) + "\n"

    # --- induction.json (the machine-readable induction contract; centroid lives here) ---
    induction = json.dumps({
        "role_id": role.role_id, "name": name, "department": dept,
        "competency": round(role.competency, 4),
        "centroid_dim": len(role.centroid), "centroid": role.centroid,
        "skill_ids": list(role.skill_ids), "engram_ids": list(role.engram_ids),
    }, ensure_ascii=False, default=str)

    return {"AGENT.md": agent_md, "skills.md": skills_md,
            "knowledge.md": knowledge_md, "induction.json": induction}


def _titlecase_words(text: str) -> str:
    return " ".join(w[:1].upper() + w[1:] for w in (text or "").split()) or "Agent"
