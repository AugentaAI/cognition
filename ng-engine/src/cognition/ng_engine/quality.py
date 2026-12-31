"""NG — the QUALITY PANEL: label-free, deterministic scores for engrams (and skills/roles).

This module addresses two questions.
  * "how good is this engram?" — an interpretable per-metric panel + a composite score/verdict, and
  * a GATE that can keep low-value membranes out of the client-facing (approved) set.

An engram's quality is a product of orthogonal, label-free factors — any one failing tanks it:

  coherence      1/(1+permeability)         a tight (low-permeability) basin, not a leaky bag
  non_triviality 1 − trivial-member share   not greetings / bare echoes / boilerplate
  informativeness saturating distinct-token substance of the summary
  support        saturating log(size)       enough evidence, not a 2-node fluke

Two further metrics are REPORTED (and optionally gated on) but NOT baked into the structural score,
because they are corpus-relative:

  salience       heat / heat_ref            was it RE-EXPERIENCED? (the honest discriminator between
                                            coherent SIGNAL and coherent NOISE — structure alone
                                            cannot tell a tight noise cluster from a tight real one;
                                            usage can. One-shot noise has low salience.)
  class_purity   argmax-posterior agreement  do members agree on the engram's class?

Deterministic and pure. Nothing here mutates the ledger; a caller decides what to do with a verdict.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import re

from cognition.at_classifier import argmax as _post_argmax
from .synthesize import (informativeness as _informativeness, is_trivial as _is_trivial,
                         _content_tokens)

# Negation / contradiction surface cues. Deterministic and lexical — a screen for CANDIDATE
# conflicts, not a proof of semantic contradiction (that would need entailment; out of scope).
_NEG = re.compile(r"\b(not|never|no|none|cannot|can't|don't|doesn't|won't|shouldn't|isn't|aren't|"
                  r"wasn't|refuse[ds]?|reject(ed|s)?|deny|denied|fail(s|ed|ure)?|incorrect|wrong|"
                  r"avoid|prohibit(ed)?|must not|do not|does not|will not|no longer)\b", re.I)


@dataclass
class QualityConfig:
    good: float = 0.55           # score >= good  -> "good"
    weak: float = 0.35           # score >= weak  -> "weak"; else "junk"
    info_ref: float = 3.0        # informativeness saturates here (~20 distinct content tokens)
    support_ref: int = 8         # support saturates at this member count
    min_salience: float = 0.0    # optional hard floor: verdict capped at "weak" below this (0=off)


@dataclass
class EngramQuality:
    coherence: float
    non_triviality: float
    informativeness: float
    support: float
    salience: float
    class_purity: float
    score: float                 # composite of the four STRUCTURAL factors, in [0, 1]
    verdict: str                 # "good" | "weak" | "junk"
    contradiction: bool = False  # members carry conflicting polarity/outcome (flag, not averaged)
    contradiction_reason: str = ""

    def as_dict(self) -> Dict:
        return {"coherence": round(self.coherence, 4), "non_triviality": round(self.non_triviality, 4),
                "informativeness": round(self.informativeness, 4), "support": round(self.support, 4),
                "salience": round(self.salience, 4), "class_purity": round(self.class_purity, 4),
                "score": round(self.score, 4), "verdict": self.verdict,
                "contradiction": self.contradiction, "contradiction_reason": self.contradiction_reason}


def contradiction(member_ids: List[str], text_of: Dict[str, str],
                  terminal_of: Optional[Dict[str, str]] = None,
                  min_share: float = 0.4, min_minority: int = 2) -> tuple:
    """Deterministic CANDIDATE-contradiction screen for a membrane. Returns (bool, reason).

    Two signals — both conservative, both lexical/telemetry (NOT semantic entailment):
      * TERMINAL conflict (PRECISE) — members recorded both a 'resolved' and a 'failed' outcome:
        the membrane fuses a success and a failure of (nominally) the same work.
      * POLARITY split (LOW-PRECISION, advisory) — the membrane is NEAR-EVENLY split between negated
        and affirmed members (minority share ≥ `min_share` AND ≥ `min_minority` on each side).
        Deliberately strict: customer-service / procedural engrams legitimately contain many
        conditionals and negations ("if NOT confirmed, do not refund"), so a mere negation COUNT
        over-flags policy text — only a genuine balance is treated as a candidate conflict.
    A flag means "surface this for review", not "proven contradictory" — the honest posture is to
    NOT silently average conflicting members into one confident engram. Terminal conflict is the
    trustworthy signal; polarity is advisory."""
    members = list(member_ids)
    n = len(members)
    if n < 2:
        return False, ""
    if terminal_of:
        terms = {terminal_of.get(m, "") for m in members}
        if "resolved" in terms and "failed" in terms:
            return True, "terminal-state conflict (resolved vs failed members)"
    n_neg = sum(1 for m in members if _NEG.search(text_of.get(m, "") or ""))
    minority = min(n_neg, n - n_neg)
    if n >= 4 and minority >= min_minority and (minority / n) >= min_share:
        return True, f"polarity split ({n_neg}/{n} members negated; advisory)"
    return False, ""


def _sat(x: float, ref: float) -> float:
    return max(0.0, min(1.0, x / ref)) if ref > 0 else 0.0


def engram_quality(engram, text_of: Dict[str, str],
                   posterior_of: Optional[Dict[str, Dict[str, float]]] = None,
                   heat_ref: float = 1.0, cfg: QualityConfig = QualityConfig(),
                   terminal_of: Optional[Dict[str, str]] = None) -> EngramQuality:
    """The panel for one engram. `heat_ref` normalizes salience (e.g. max living-engram heat);
    `posterior_of` (optional) enables class purity; `terminal_of` (optional) enables the
    contradiction screen. Deterministic."""
    members = list(engram.member_ids)
    n = max(1, len(members))
    coherence = 1.0 / (1.0 + max(0.0, float(engram.permeability)))
    nontrivial_members = sum(1 for m in members if not _is_trivial(text_of.get(m, "")))
    non_triviality = nontrivial_members / n
    if _is_trivial(engram.summary or ""):
        non_triviality *= 0.5                                   # a trivial HEADLINE is a strong penalty
    informativeness = _sat(_informativeness(engram.summary or ""), cfg.info_ref)
    support = _sat(math.log1p(len(members)), math.log1p(cfg.support_ref))
    salience = _sat(float(engram.heat), heat_ref) if heat_ref > 0 else 0.0

    class_purity = 1.0
    if posterior_of:
        agree = sum(1 for m in members
                    if m in posterior_of and _post_argmax(posterior_of[m]) == engram.memory_class)
        seen = sum(1 for m in members if m in posterior_of)
        class_purity = (agree / seen) if seen else 1.0

    # geometric mean of the four structural factors (weights sum to 1): any weak dimension drags it
    eps = 1e-6
    score = (max(eps, coherence) ** 0.35 * max(eps, non_triviality) ** 0.25
             * max(eps, informativeness) ** 0.25 * max(eps, support) ** 0.15)
    verdict = "good" if score >= cfg.good else ("weak" if score >= cfg.weak else "junk")
    if cfg.min_salience > 0 and salience < cfg.min_salience and verdict == "good":
        verdict = "weak"                                        # usage floor: unused ⇒ not client-grade
    contra, reason = contradiction(members, text_of, terminal_of)
    return EngramQuality(coherence, non_triviality, informativeness, support, salience,
                         class_purity, score, verdict, contradiction=contra,
                         contradiction_reason=reason)


def score_ledger(engrams: List, text_of: Dict[str, str],
                 posterior_of: Optional[Dict[str, Dict[str, float]]] = None,
                 cfg: QualityConfig = QualityConfig(),
                 terminal_of: Optional[Dict[str, str]] = None) -> Dict[str, EngramQuality]:
    """Quality panel for every living engram, with salience normalized against the LEDGER's max
    heat (so salience is relative within this engram space). Returns {engram_id -> EngramQuality}."""
    living = [e for e in engrams if getattr(e, "status", "active") != "forgotten"]
    heat_ref = max((float(e.heat) for e in living), default=0.0) or 1.0
    return {e.engram_id: engram_quality(e, text_of, posterior_of, heat_ref, cfg, terminal_of)
            for e in living}


def find_redundant(engrams: List, emb_of_id: Dict, *, alpha: float = 0.1, tau: float = 0.2,
                   theta: float = 0.1, min_overlap: float = 0.3,
                   keeper_max_members: int = 64) -> Dict[str, str]:
    """SRIT in its CORRECT domain — a between-ENGRAM redundancy check at consolidation.

    For each living engram (weakest first), find the strongest topically-overlapping engram
    (centroid cosine ≥ min_overlap) and run SRIT: is the weaker engram's centroid conformally NOVEL
    relative to the stronger engram's members? If NOT (residual low, p high), the weaker engram is a
    subspace-duplicate that adds nothing — mark it redundant OF the stronger. Topic-scoped so
    unrelated engrams are never compared; deterministic. Returns {redundant_id -> kept_id}.

    The candidate is compared with the nearest other engram. This avoids scoring
    it against its own members."""
    import numpy as np
    from ._kernel.srit import srit_test

    living = [e for e in engrams if getattr(e, "status", "active") != "forgotten" and e.member_ids]
    cent: Dict[str, "np.ndarray"] = {}
    for e in living:
        vs = [emb_of_id[m] for m in e.member_ids if m in emb_of_id]
        if vs:
            c = np.mean(vs, axis=0)
            nrm = float(np.linalg.norm(c))
            cent[e.engram_id] = c / nrm if nrm > 0 else c
    order = sorted(living, key=lambda e: (-float(e.strength), e.engram_id))   # keepers first
    redundant: Dict[str, str] = {}
    for i, e in enumerate(order):
        if e.engram_id not in cent:
            continue
        best, best_sim = None, min_overlap
        for s in order[:i]:                              # only STRONGER engrams can be the keeper
            if s.engram_id in redundant or s.engram_id not in cent:
                continue
            sim = float(cent[e.engram_id] @ cent[s.engram_id])
            if sim >= best_sim:
                best_sim, best = sim, s
        if best is None:
            continue
        # PERFORMANCE bound only: cap the keeper's members (its most-central ones) fed to the SVD,
        # so a 200+-node membrane doesn't cost an O(n·d^2) solve. Keep this LARGE — shrinking it
        # raises SRIT's conformal p-floor 1/(k+1) above alpha and would spuriously flag everything.
        kc = cent[best.engram_id]
        km = sorted((m for m in best.member_ids if m in emb_of_id),
                    key=lambda m: -float(emb_of_id[m] @ kc))[:max(2, keeper_max_members)]
        members = np.array([emb_of_id[m] for m in km])
        if members.shape[0] < 2:
            continue
        try:
            res = srit_test(cent[e.engram_id], members, alpha=alpha, tau=tau, theta=theta)
        except Exception:
            continue
        if not res.informative:                          # adds no new direction ⇒ redundant
            redundant[e.engram_id] = best.engram_id
    return redundant


def split_contradiction(member_ids: List[str], text_of: Dict[str, str],
                        terminal_of: Optional[Dict[str, str]] = None) -> tuple:
    """Partition a contradictory membrane into its two CONFLICTING positions, so a consumer can
    present them separately instead of averaging them into one engram. Returns (groups, basis):
    `groups` is a list of member-id lists (usually two), `basis` is 'terminal' or 'polarity'; empty
    when no clean split exists.

    NOTE: this partitions the EXISTING members for presentation — it does NOT re-run the spectral
    membrane solve. Deterministic. Terminal split
    (resolved vs failed) is preferred over the advisory polarity split when both apply."""
    members = list(member_ids)
    if terminal_of:
        res = [m for m in members if terminal_of.get(m) == "resolved"]
        fail = [m for m in members if terminal_of.get(m) == "failed"]
        if res and fail:
            return [res, fail], "terminal"
    neg = [m for m in members if _NEG.search(text_of.get(m, "") or "")]
    pos = [m for m in members if m not in set(neg)]
    if len(neg) >= 2 and len(pos) >= 2:
        return [pos, neg], "polarity"
    return [], ""


def client_facing(engrams: List, allow=("good", "weak", "")) -> List:
    """The client-facing view: living engrams whose quality verdict is acceptable — excludes
    'junk' and 'redundant'. Unscored engrams (verdict '') pass by default, so with the quality
    pass OFF this is exactly `living()` (back-compatible)."""
    allow = set(allow)
    return [e for e in engrams
            if getattr(e, "status", "active") != "forgotten"
            and getattr(e, "quality_verdict", "") in allow]


# ============================================================================================
# NODE ADMISSION — keep transcript small-talk OUT of the engram space (so it never forms an engram).
#
# The post-hoc quality panel above scores a FORMED membrane; by then a chit-chat membrane has already
# consumed capacity and pulled real nodes into a mixed bag. Admission filters at ingestion, before
# replay, on two orthogonal signals:
#   (1) LEXICAL   — greetings / echoes / boilerplate (is_trivial) and filler-dominated chatter.
#   (2) OFF-CORPUS— a node whose vocabulary barely overlaps the corpus's RECURRING themes. Domain
#                   facts reuse recurring domain vocabulary ("order", "shipment", "refund"); a
#                   one-off aside ("blue skies") uses idiosyncratic tokens that
#                   appear nowhere else. This is the signal a per-sentence lexical test cannot see.
# Both are deterministic. Admission is CONSERVATIVE by design: a substantive short fact still passes.
# ============================================================================================
_FILLER = {
    "like", "yeah", "yep", "nope", "okay", "hmm", "anyway", "honestly", "basically", "literally",
    "actually", "bro", "dude", "guys", "gonna", "wanna", "gotta", "kinda", "sorta", "whatever",
    "cool", "awesome", "haha", "lol", "really", "just", "mean", "guess", "maybe", "probably",
    "stuff", "thing", "things", "somebody", "someone", "something", "wow", "man", "kind",
}


def experiential_value(text: str) -> float:
    """A [0,1] estimate of how much STANDALONE engram value one node's text carries. Low for
    conversational filler / chit-chat, higher for substantive statements. Lexical, deterministic."""
    toks = _content_tokens(text)
    if not toks:
        return 0.0
    distinct = set(toks)
    filler = sum(1 for t in distinct if t in _FILLER)
    substance = len(distinct) - filler
    if substance <= 0:
        return 0.0
    base = min(1.0, math.log1p(substance) / math.log1p(10.0))     # ~1.0 at ~10 distinct substantive
    return max(0.0, base - filler / len(toks))                    # penalise filler dominance


def admissible_experience(text: str, *, min_value: float = 0.2) -> bool:
    """Lexical/structural admission: reject boilerplate/greetings/echoes (is_trivial) and
    filler-dominated chit-chat. Conservative — a substantive short fact still passes."""
    return (not _is_trivial(text)) and experiential_value(text) >= min_value


def corpus_relevance(text: str, df: Dict[str, int], *, salient_min_df: int = 3) -> float:
    """Fraction of a node's distinct content tokens that RECUR across the corpus (document
    frequency >= salient_min_df). Peripheral one-off chatter scores low; on-theme text scores high."""
    distinct = set(_content_tokens(text))
    if not distinct:
        return 0.0
    salient = sum(1 for t in distinct if df.get(t, 0) >= salient_min_df)
    return salient / len(distinct)


def filter_experiences(nodes, *, min_value: float = 0.2, min_relevance: float = 0.0,
                       salient_min_df: int = 3):
    """Batch admission over a whole corpus, run on the ingested node list BEFORE `replay` so junk
    never forms an engram. Deterministic, order-preserving, never mutates a node. Returns
    (kept_nodes, report).

    The lexical filter removes greetings, boilerplate and filler-dominated text.
    Setting `min_relevance` above zero also requires recurring vocabulary. This
    heuristic can miss useful facts expressed in rare words and keep asides that
    merely share common words with informative claims."""
    from collections import Counter
    toks_of = {id(n): _content_tokens(n.text) for n in nodes}
    df: Counter = Counter()
    for n in nodes:
        for t in set(toks_of[id(n)]):
            df[t] += 1
    kept, drop_lexical, drop_offcorpus = [], [], []
    for n in nodes:
        if not admissible_experience(n.text, min_value=min_value):
            drop_lexical.append(n)
            continue
        distinct = set(toks_of[id(n)])
        salient = sum(1 for t in distinct if df[t] >= salient_min_df)
        if (salient / len(distinct) if distinct else 0.0) < min_relevance:
            drop_offcorpus.append(n)
            continue
        kept.append(n)
    report = {"n_in": len(nodes), "kept": len(kept),
              "dropped_lexical": len(drop_lexical), "dropped_offcorpus": len(drop_offcorpus)}
    return kept, report
