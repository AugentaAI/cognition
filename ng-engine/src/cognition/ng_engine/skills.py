"""NG — SKILL induction: reusable how-tos distilled from stable procedural engrams.

NG synthesizes ENGRAMS: metastable units of knowledge with lineage. A SKILL is a
second-order artifact — the reusable, ordered how-to that a *procedural* engram encodes once it
has proven itself. The distinction the yield matrix draws:

    an engram answers "what do we know";  a skill answers "what can we reliably DO".

We do NOT mint a skill from every procedural engram. A procedural engram earns skill status only
when it is both

  * STABLE   — it survived several consolidation epochs (recurrence: the workflow was practised
               repeatedly, not seen once), and
  * STRONG   — its strength / permeability clear a gate (a metastable basin, not a leaky one),

which is exactly the "don't certify a one-off attempt as a reusable procedure" discipline that
yield-matrix terminal routing enforces at typing time, applied now at the recurrence scale. A failed
or abandoned procedural trajectory was already re-typed away from `procedural` upstream, so it
never reaches this layer.

Two layers, held apart (a deterministic-structure / sampled-prose honesty split):
  * STRUCTURE is DETERMINISTIC — which engrams qualify, which merge, the ordered step list
    (distinct member texts in canonical order), and the provenance back to the source engrams.
    Re-running the same ledger yields byte-identical skills.
  * PROSE is a SAMPLED layer — `refine_with_llm` optionally rewrites the title and steps into
    imperative form via the class-conditioned summarizer. It is off by default and clearly
    labelled sampled wherever it is used; the structural steps stand on their own without it.

A skill is PROPOSED, never auto-approved: `status` starts "proposed" and only a human gate
(`approve_skills`, or `induce_skills(..., approve=True)` in a controlled benchmark) flips it to
"approved". Nothing here certifies a reusable procedure without sign-off.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ._util import jaccard as _jaccard, num_suffix as _num
from .contract import iso
from .engram import Engram, EngramLedger
from .interpret import LineageProfile

_WS = re.compile(r"\s+")
_RECUR_SUFFIX = re.compile(r"\s*\(again,\s*day\s*\d+\)\s*$", re.IGNORECASE)


def _norm(text: str) -> str:
    """Canonical key for deduplicating near-identical step texts (whitespace + the synthetic
    '(again, day N)' reinforcement suffix collapse; case-folded)."""
    return _WS.sub(" ", _RECUR_SUFFIX.sub("", text or "").strip()).lower()


@dataclass
class Skill:
    """A reusable how-to induced from one or more stable procedural engrams. Structure is
    deterministic; `title`/`steps` may be refined by a sampled LLM pass (see refine_with_llm)."""
    skill_id: str
    title: str
    steps: List[str]                                   # ordered, de-duplicated procedure steps
    engram_ids: List[str]                              # provenance: source procedural engrams
    member_ids: List[str]                              # underlying exp-nodes
    strength: float                                    # max source-engram strength
    epochs_stable: int                                 # consolidation epochs the source persisted
    born_t: datetime
    status: str = "proposed"                           # proposed | approved (human gate)
    prose_source: str = "structural"                   # structural | llm (labels the title/steps)
    description: str = ""                              # one-line synthesized description (loader frontmatter)
    # --- lineage / evolution (SkillLedger-managed; empty for a bare induce_skills candidate) ---
    quality: float = 0.0                               # informativeness score (see skill_quality)
    peak_quality: float = 0.0
    quality_history: List[Tuple[str, float]] = field(default_factory=list)   # (iso_t, quality)
    changelog: List[LineageProfile] = field(default_factory=list)
    lifecycle: str = "active"                          # active | weakened | forgotten (ledger)

    def size_str(self) -> str:
        n = len(self.steps)
        return f"{n} step{'s' if n != 1 else ''}"


@dataclass
class SkillInductionConfig:
    """Gates for promoting a procedural engram to a candidate skill. Defaults are deliberately
    conservative — a skill is a claim of reliability."""
    min_epochs_stable: int = 3          # must have survived >= this many consolidation epochs
    min_strength: float = 0.5           # source-engram strength gate (metastable, not leaky)
    max_permeability: float = 2.0       # leaky (high-permeability) membranes do not qualify
    min_steps: int = 2                  # a one-step "procedure" is a fact, not a skill
    merge_jaccard: float = 0.3          # source engrams sharing >= this member overlap merge
    include_weakened: bool = False      # by default only 'active' engrams; weakened excluded
    # Procedural-CORE induction (off by default). A topic membrane often ends up semantic-majority
    # yet contains a strong procedural sub-population (the how-to steps embedded in descriptive
    # prose). When on, such a membrane also seeds a skill — but built ONLY from its procedural
    # member nodes, so a pure-fact membrane never becomes a skill. Requires class_of_node.
    from_procedural_core: bool = False
    min_core: int = 3                   # min procedural member nodes for a non-procedural engram to qualify

    def validate(self) -> None:
        if self.min_epochs_stable < 1:
            raise ValueError("min_epochs_stable must be >= 1")
        if self.min_steps < 1:
            raise ValueError("min_steps must be >= 1")
        if not (0.0 <= self.merge_jaccard <= 1.0):
            raise ValueError("merge_jaccard must lie in [0, 1]")


def _epochs_stable(e: Engram) -> int:
    """How many consolidation epochs this engram has been observed in. Each reconcile appends one
    (t, strength) sample, so the length of the strength history is the epoch count it lived."""
    return len(e.strength_history)


def _qualifies_nonclass(e: Engram, cfg: SkillInductionConfig) -> bool:
    """The stability/strength/permeability gates, independent of memory class (shared by the
    procedural-engram path and the procedural-core path)."""
    if e.status == "forgotten":
        return False
    if e.status == "weakened" and not cfg.include_weakened:
        return False
    if _epochs_stable(e) < cfg.min_epochs_stable:
        return False
    if e.strength < cfg.min_strength:
        return False
    if e.permeability > cfg.max_permeability:
        return False
    return True


def _qualifies(e: Engram, cfg: SkillInductionConfig) -> bool:
    return e.memory_class == "procedural" and _qualifies_nonclass(e, cfg)


def _merge_groups(engrams: List[Engram], merge_jaccard: float) -> List[List[Engram]]:
    """Union procedural engrams whose member sets overlap (a workflow re-formed under a new
    lineage id, or two facets of one procedure): greedy union-find over member-id Jaccard,
    deterministic in the ledger's engram order. merge_jaccard <= 0 disables merging."""
    n = len(engrams)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if merge_jaccard > 0:
        for i in range(n):
            for j in range(i + 1, n):
                if _jaccard(engrams[i].member_ids, engrams[j].member_ids) >= merge_jaccard:
                    parent[find(i)] = find(j)
    groups: Dict[int, List[Engram]] = {}
    for i, e in enumerate(engrams):
        groups.setdefault(find(i), []).append(e)
    # order groups by the earliest (numeric-smallest) engram id they contain, for stable ids
    ordered = sorted(groups.values(),
                     key=lambda g: min(_num(e.engram_id) for e in g))
    return ordered


def _ordered_steps(group: List[Engram], text_of_node: Dict[str, str],
                   order_key: Optional[Dict[str, float]]) -> List[str]:
    """Distinct step texts across the group's members, in canonical order. Order is by
    `order_key` (e.g. a timestamp or planted step index) when supplied, else by member-id;
    near-duplicate reinforcements collapse to one step via _norm."""
    members: List[str] = []
    seen_member = set()
    for e in group:
        for m in e.member_ids:
            if m not in seen_member:
                seen_member.add(m)
                members.append(m)
    if order_key is not None:
        members.sort(key=lambda m: (order_key.get(m, float("inf")), m))
    else:
        members.sort()
    steps: List[str] = []
    seen_text = set()
    for m in members:
        txt = (text_of_node or {}).get(m, "")
        key = _norm(txt)
        if not key or key in seen_text:
            continue
        seen_text.add(key)
        steps.append(_RECUR_SUFFIX.sub("", txt).strip())
    return steps


_STOPWORDS = {"the", "a", "an", "to", "of", "and", "for", "with", "that", "this", "in", "on", "at",
              "is", "it", "i", "you", "we", "used", "ran", "a", "then", "from", "into", "as", "by"}


def compose_skill_prose(steps: List[str]) -> Tuple[str, str]:
    """Deterministically COMPOSE a clean title + one-line description from the (already distilled,
    clean) action steps — synthesis, not extraction. The title is the salient content words across
    the steps (deduped, stopword-free); the description names the shape + the first few actions. No
    raw transcript can reach here (the distiller cleaned the steps), and nothing is copied verbatim
    from a single member. An LLM pass may later replace both with better prose."""
    if not steps:
        return ("procedure", "A reusable procedure.")
    words: List[str] = []
    for s in steps:
        for w in re.findall(r"[A-Za-z][A-Za-z0-9]+", s.lower()):
            if w not in _STOPWORDS and w not in words:
                words.append(w)
    title = " ".join(words[:5]) or "procedure"
    lead = "; ".join(steps[:3])
    description = (f"A {len(steps)}-step procedure — {lead}"
                  + ("; …" if len(steps) > 3 else ".")).strip()
    return (title, description)


def _title_from(group: List[Engram], steps: List[str]) -> str:
    """Deterministic structural title: the source core summary trimmed to a short phrase (the
    LLM refiner may replace this with an imperative name). Falls back to the first step."""
    core = ""
    for e in sorted(group, key=lambda e: -e.strength):
        if e.summary:
            core = e.summary
            break
    core = _RECUR_SUFFIX.sub("", core).strip() or (steps[0] if steps else "procedure")
    words = core.split()
    return " ".join(words[:9]) + ("…" if len(words) > 9 else "")


def induce_skills(ledger: EngramLedger, text_of_node: Dict[str, str],
                  cfg: SkillInductionConfig = SkillInductionConfig(),
                  order_key: Optional[Dict[str, float]] = None,
                  approve: bool = False,
                  class_of_node: Optional[Dict[str, str]] = None) -> List[Skill]:
    """Induce candidate skills from the ledger's stable procedural engrams — and, when
    `cfg.from_procedural_core` is set and `class_of_node` is supplied, from the procedural CORE of
    otherwise-non-procedural (e.g. semantic-majority topic) membranes, built from their procedural
    member nodes only.

    Deterministic in (ledger contents, text_of_node, order_key). `approve=True` flips every
    induced skill to 'approved' (use ONLY behind a human gate / in a controlled benchmark);
    the default leaves them 'proposed'. Returns skills in stable id order.
    """
    cfg.validate()
    candidates = [e for e in ledger.engrams.values() if _qualifies(e, cfg)]
    if cfg.from_procedural_core and class_of_node:
        for e in ledger.engrams.values():
            if e.memory_class == "procedural":
                continue                               # already covered (whole-membrane) above
            if not _qualifies_nonclass(e, cfg):
                continue
            core = [m for m in e.member_ids if class_of_node.get(m) == "procedural"]
            if len(core) >= cfg.min_core:
                # a restricted view: same engram identity, member set = its procedural core only,
                # so steps/prose are built from the how-to nodes, not the descriptive ones.
                candidates.append(replace(e, member_ids=core))
    candidates = sorted(candidates, key=lambda e: _num(e.engram_id))
    skills: List[Skill] = []
    counter = 0
    for group in _merge_groups(candidates, cfg.merge_jaccard):
        steps = _ordered_steps(group, text_of_node, order_key)
        if len(steps) < cfg.min_steps:
            continue
        counter += 1
        member_ids: List[str] = []
        seen = set()
        for e in group:
            for m in e.member_ids:
                if m not in seen:
                    seen.add(m)
                    member_ids.append(m)
        born = min(group, key=lambda e: e.born_t).born_t
        title, description = compose_skill_prose(steps)   # synthesized (non-extractive), not a member text
        skills.append(Skill(
            skill_id=f"s{counter:03d}",
            title=title,
            steps=steps,
            description=description,
            engram_ids=sorted((e.engram_id for e in group), key=_num),
            member_ids=member_ids,
            strength=round(max(e.strength for e in group), 3),
            epochs_stable=max(_epochs_stable(e) for e in group),
            born_t=born,
            status="approved" if approve else "proposed",
        ))
    return skills


STABILITY_TARGET = 3            # epochs of recurrence at which the stability factor saturates
SKILL_WEAKENED_FRACTION = 0.5  # a skill weakens below this fraction of its peak quality


def skill_quality(skill: Skill, engrams_by_id: Optional[Dict[str, Engram]] = None) -> float:
    """A skill's quality rises with the
    informativeness of its source engrams, the completeness of its step list, and its stability
    (recurrence across consolidation epochs). Relative score (not normalised to [0,1]):

        quality = mean(source engram strength) · log1p(#steps) · min(1, epochs_stable / TARGET)

    Falls back to the skill's own `strength` (max source-engram strength) when the engram table is
    not supplied. Deterministic."""
    src = [engrams_by_id[e] for e in skill.engram_ids
           if engrams_by_id and e in engrams_by_id] if engrams_by_id else []
    eng_strength = (sum(e.strength for e in src) / len(src)) if src else skill.strength
    step_factor = math.log1p(len(skill.steps))
    stability = min(1.0, skill.epochs_stable / float(STABILITY_TARGET))
    return round(eng_strength * step_factor * stability, 4)


class SkillLedger:
    """Lineage for skills: stable identity, quality trajectory, and a changelog across epochs.

    `induce_skills` is stateless (fresh order-based ids each call); this ledger reconciles each
    epoch's induced candidates against the living skills — matched by source-engram-id overlap —
    so a skill keeps ONE stable id (`sk###`) as it evolves, accrues a `quality_history`, and is
    marked `forgotten` when its supporting procedural engram no longer qualifies. Mirrors
    EngramLedger. Deterministic in (candidates, engram table)."""

    def __init__(self, match_jaccard: float = 0.3):
        if not (0.0 < match_jaccard <= 1.0):
            raise ValueError("match_jaccard must lie in (0, 1]")
        self.match_jaccard = float(match_jaccard)
        self.skills: Dict[str, Skill] = {}       # lineage id (sk###) -> Skill
        self._counter = 0

    def living(self) -> List[Skill]:
        return [s for s in self.skills.values() if s.lifecycle != "forgotten"]

    def get(self, skill_id: str) -> Optional[Skill]:
        return self.skills.get(skill_id)

    def quality_curves(self) -> Dict[str, List[Tuple[str, float]]]:
        """lineage id -> [(t, quality)]: the skill state trajectory across neuro-epochs."""
        return {sid: list(self.skills[sid].quality_history)
                for sid in sorted(self.skills, key=_num)}

    def reconcile(self, candidates: Sequence[Skill], t: datetime,
                  engrams_by_id: Optional[Dict[str, Engram]] = None) -> List[LineageProfile]:
        """Fold this epoch's induced skills into the ledger; returns the lineage events."""
        events: List[LineageProfile] = []
        living = self.living()
        pairs = sorted(
            ((_jaccard(c.engram_ids, s.engram_ids), ci, s.skill_id)
             for ci, c in enumerate(candidates) for s in living),
            key=lambda p: (-p[0], p[1], p[2]))
        matched_c: Dict[int, str] = {}
        matched_s: set = set()
        for j, ci, sid in pairs:
            if j < self.match_jaccard:
                break
            if ci in matched_c or sid in matched_s:
                continue
            matched_c[ci] = sid
            matched_s.add(sid)

        for ci, cand in enumerate(candidates):
            q = skill_quality(cand, engrams_by_id)
            if ci in matched_c:                                   # CONTINUE / EVOLVE
                s = self.skills[matched_c[ci]]
                changed = (s.steps != cand.steps or set(s.engram_ids) != set(cand.engram_ids))
                s.title, s.steps = cand.title, cand.steps
                s.engram_ids, s.member_ids = cand.engram_ids, cand.member_ids
                s.strength, s.epochs_stable = cand.strength, cand.epochs_stable
                s.quality = q
                s.peak_quality = max(s.peak_quality, q)
                s.quality_history.append((iso(t), q))
                if changed:
                    events.append(_skill_event(s, t, "evolved", "steps/sources updated"))
                if s.lifecycle == "active" and s.peak_quality > 0 and q < SKILL_WEAKENED_FRACTION * s.peak_quality:
                    s.lifecycle = "weakened"
                    events.append(_skill_event(s, t, "weakened", f"quality {q:.2f} below half peak"))
                elif s.lifecycle == "weakened" and q >= SKILL_WEAKENED_FRACTION * s.peak_quality:
                    s.lifecycle = "active"
                    events.append(_skill_event(s, t, "recovered", f"quality back to {q:.2f}"))
            else:                                                 # BORN
                self._counter += 1
                # Copy rather than mutate `cand` in place: callers that inspect/store the
                # candidate list before reconciling must not see its ids change underneath them.
                born = replace(cand, skill_id=f"sk{self._counter:03d}", quality=q, peak_quality=q,
                              lifecycle="active", quality_history=[(iso(t), q)])
                self.skills[born.skill_id] = born
                events.append(_skill_event(born, t, "born",
                                           f"“{born.title[:48]}” · {len(born.steps)} steps"))

        for s in living:                                          # FORGOTTEN (no candidate matched)
            if s.skill_id not in matched_s:
                s.lifecycle = "forgotten"
                s.quality = 0.0
                s.quality_history.append((iso(t), 0.0))
                events.append(_skill_event(s, t, "forgotten", "source engram no longer qualifies"))
        return events


def _skill_event(s: Skill, t: datetime, kind: str, detail: str) -> LineageProfile:
    ev = LineageProfile(t=iso(t), engram_id=s.skill_id, kind=kind, detail=detail,
                        members_before=len(s.steps), members_after=len(s.steps),
                        strength=round(s.quality, 3), stage="skill-lineage")
    s.changelog.append(ev)
    return ev


def approve_skills(skills: Sequence[Skill], skill_ids: Sequence[str]) -> int:
    """Human gate: flip the named proposed skills to 'approved'. Returns the count approved."""
    wanted = set(skill_ids)
    n = 0
    for s in skills:
        if s.skill_id in wanted and s.status != "approved":
            s.status = "approved"
            n += 1
    return n


# --------------------------------------------------------------------- sampled prose layer
_TITLE_STOP = set(
    "the a an and or of to for in on at by with from into over under is are be as it its this that "
    "your you we our their they them then than so if when while use using add set get run make made "
    "before after each all any new via not no do does done here there".split())
_TITLE_WORD = re.compile(r"[A-Za-z][A-Za-z0-9-]+")


def _good_title(t: str) -> bool:
    """A non-degenerate title: 2–9 words, mostly alphabetic, not a mid-sentence fragment/artifact
    (guards against weak-model output like 'scaffold place now encoding two' or 'll compare live')."""
    if not t:
        return False
    words = t.split()
    if not (2 <= len(words) <= 9):
        return False
    if sum(1 for w in words if any(c.isalpha() for c in w)) / len(words) < 0.7:
        return False
    if words[0].lower() in _TITLE_STOP or words[-1].lower() in {"the", "a", "an", "of", "to", "and", "or"}:
        return False
    return True


def _compose_title(steps: Sequence[str]) -> str:
    """Deterministic, NON-extractive fallback title: the most salient content words across the (clean)
    steps, title-cased. Clean by construction — never a raw member fragment. Deterministic (Counter
    ties break on first-seen order over a fixed step list)."""
    from collections import Counter
    c: Counter = Counter()
    for s in steps:
        for w in _TITLE_WORD.findall(s.lower()):
            if len(w) > 2 and w not in _TITLE_STOP:
                c[w] += 1
    top = [w for w, _ in c.most_common(4)]
    return " ".join(w.capitalize() for w in top) or "Procedure"


def llm_skill_prose(skill: "Skill", summarizer, obs_by_id: Dict) -> "Skill":
    """SAMPLED, non-deterministic. Synthesize imperative STEPS for a skill from its member texts via
    the LLM (`llm.build_llm`, a mini-class model over OpenRouter) — the abstraction the
    extractive composer cannot do — then derive a short
    TITLE from those clean steps (validated, with a deterministic salient-word fallback so a weak model
    never yields a garbage or extractive name). Steps pass the summarizer's entailment gate WHEN one
    is set; it is opt-in (NEUROGENESIS_LLM_GATE, off by default), so by default only
    the prompt's "use only the notes" guards against fabrication. Emittability is gated on the
    STEPS (the substance): `prose_source='llm'` iff ≥2 accepted steps synthesized (the title is
    clean by construction), else 'structural'. Never raises."""
    try:
        present = [m for m in skill.member_ids if m in obs_by_id]
        supporting = [obs_by_id[m].text for m in present if getattr(obs_by_id[m], "text", "")]
        supporting = supporting[:12]                      # cap the prompt to the top members
        if not supporting:
            return skill
        gen = summarizer.generate
        gate = getattr(summarizer, "gate", None)
        et = getattr(summarizer, "entail_threshold", 0.5)
        ct = getattr(summarizer, "contradict_threshold", 0.5)

        def _ok(cand: str) -> bool:
            if not cand:
                return False
            if gate is None:
                return True
            try:
                entail, contradict = gate(cand, supporting)
            except Exception:
                return False
            return entail >= et and contradict < ct

        bullets = "\n".join(f"- {t}" for t in supporting)
        steps_ok = False
        raw = gen("Rewrite the notes below as 2 to 6 short imperative steps, one per line, numbered. "
                  "Use only the notes; add no new facts and name no individuals.\n\n"
                  f"{bullets}\n\nSteps:") or ""
        steps = [re.sub(r"^\s*\d+[.)]\s*", "", ln).strip() for ln in raw.splitlines()
                 if re.match(r"^\s*\d+[.)]", ln)]
        steps = [s for s in steps if _ok(s)][:6]
        if len(steps) >= 2:
            skill.steps = steps
            steps_ok = True
        # TITLE: derive from the CLEAN synthesized STEPS, not the raw members — a short label
        # is not the substance, and titling from noisy members is what produced garbage extractive-ish
        # titles ("scaffold place now encoding two"). Synthesize from the steps, validate non-degenerate,
        # and fall back to a DETERMINISTIC salient-word title (never a raw member fragment) so a weak
        # model can't yield a bad or extractive name. Emittability is gated on the STEPS (the substance).
        if steps_ok:
            step_bullets = "\n".join(f"- {s}" for s in steps)
            cand = (gen("Give a short imperative skill title, 3 to 8 words, for this procedure. "
                        "Use only these steps; add no new facts and name no individuals.\n\n"
                        f"{step_bullets}\n\nTitle:") or "").strip().strip('"').split("\n")[0][:80]
            skill.title = cand if (_good_title(cand) and _ok(cand)) else _compose_title(steps)
        skill.prose_source = "llm" if steps_ok else "structural"
    except Exception:
        skill.prose_source = "structural"
    return skill


def refine_with_llm(skill: Skill, summarizer, obs_by_id: Dict, emb_by_id: Dict) -> Skill:
    """SAMPLED, non-deterministic. Rewrite a skill's title/steps into imperative prose using a
    class-conditioned summarizer (e.g. an `llm.LlmSummarizer` with `current_class` set to
    'skill'/'procedural'). Never raises: on any failure the structural skill is returned unchanged, and
    `prose_source` records whether the LLM pass actually produced text ('llm') or fell through
    ('structural'). The summarizer follows the deterministic-structure / sampled-prose split above.
    """
    try:
        from ._kernel.models import Cluster
        import numpy as np
        present = [m for m in skill.member_ids if m in obs_by_id and m in emb_by_id]
        if not present:
            return skill
        if hasattr(summarizer, "current_class"):
            summarizer.current_class = "skill"
        centroid = np.mean([emb_by_id[m] for m in present], axis=0)
        cl = Cluster(cluster_id=f"c{skill.skill_id}", member_ids=present,
                     centroid=centroid.tolist(), density=0.0, confidence=1.0)
        mem = summarizer.summarize(cl, obs_by_id, emb_by_id)
        if mem and getattr(mem, "summary", "").strip():
            skill.title = mem.summary.strip()
            skill.prose_source = "llm"
    except Exception:
        skill.prose_source = "structural"
    return skill


# --------------------------------------------------------------------------- professional render
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def skill_slug(skill: "Skill") -> str:
    """A stable, filesystem/loader-safe kebab name for the skill (the SKILL.md `name` key). Derived
    from the synthesized title; bounded to 6 words / 48 chars; falls back to the skill id."""
    s = _SLUG_RE.sub("-", (skill.title or "").lower()).strip("-")
    s = "-".join(s.split("-")[:6])[:48].strip("-")
    return s or (skill.skill_id or "skill")


def skill_dirname(skill: "Skill") -> str:
    """Canonical on-disk directory name for a skill (`<skill_id>-<slug>`). Shared by the skill
    writer and the agent-role skills manifest so cross-file links always resolve."""
    return f"{skill.skill_id}-{skill_slug(skill)}"


def _titlecase(text: str) -> str:
    return " ".join(w[:1].upper() + w[1:] for w in (text or "").split()) or "Procedure"


_SENT_END = re.compile(r"(?<=[.!?])\s")


def concise_step(text: str, max_chars: int = 180) -> str:
    """A skill STEP should read as a single action, not a copied paragraph. Keep the first sentence;
    hard-cap length. Deterministic — presentation only; the full member text stays in provenance.
    (Doc-prose procedures still yield descriptive rather than imperative steps — that rewrite needs
    the LLM step refiner; this only bounds verbosity so the rendered skill stays scannable.)"""
    s = _WS.sub(" ", (text or "").strip())
    first = _SENT_END.split(s, 1)[0].strip()
    if len(first) > max_chars:
        first = first[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return first or s[:max_chars]


def render_skill_md(skill: "Skill") -> str:
    """Render a skill as a PROFESSIONAL, inducible SKILL.md that a coding agent can load directly.

    The loader contract is honoured strictly: the YAML frontmatter carries ONLY `name` + `description`
    (the two keys a skill loader reads). Every NG-internal field (skill_id,
    quality, status, lineage, provenance) lives in a trailing HTML comment — visible to a human and
    to lineage tooling, invisible to the loader. The body is clean imperative markdown; steps are the
    already-distilled, hermetic action phrases (no raw transcript, no machine paths). Deterministic:
    the same skill renders byte-identically."""
    name = skill_slug(skill)
    steps = [concise_step(s) for s in (skill.steps or [])]
    n = len(steps)
    lead = "; ".join(steps[:3]) + ("; …" if n > 3 else ".")
    desc = f"A {n}-step procedure — {lead}" if steps else "A reusable procedure."
    step_lines = "\n".join(f"{i + 1}. {st}" for i, st in enumerate(steps)) or "1. (no steps recorded)"
    when = (f"Use this skill when the task calls for **{_titlecase(skill.title).lower()}**. "
            f"It codifies a procedure that recurred across {skill.epochs_stable} consolidation "
            f"epoch(s), so it is a settled way of working rather than a one-off.")
    prov = json.dumps({
        "skill_id": skill.skill_id, "status": skill.status, "lifecycle": skill.lifecycle,
        "prose_source": skill.prose_source, "quality": round(skill.quality, 4),
        "strength": round(skill.strength, 4), "epochs_stable": skill.epochs_stable,
        "source_engrams": skill.engram_ids, "born": iso(skill.born_t),
    }, ensure_ascii=False, default=str)
    return (
        f"---\n"
        f"name: {name}\n"
        f"description: {desc}\n"
        f"---\n\n"
        f"# {_titlecase(skill.title)}\n\n"
        f"{desc}\n\n"
        f"## Steps\n\n"
        f"{step_lines}\n\n"
        f"## When to use\n\n"
        f"{when}\n\n"
        f"<!-- ng-provenance: {prov} -->\n"
    )
