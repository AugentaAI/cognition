"""Deterministic posterior over semantic, procedural, episodic and prospective classes.

A node's text supplies surface cues. For agent trajectories, the role and tool
fields add structural evidence. A uniform prior smooths the posterior. Use
argmax for a single hard label, or trajectory_class for the detailed taxonomy.
"""
from __future__ import annotations

import re
from typing import Dict, Optional

# Canonical class order for the posterior vector — the single source of truth for the four
# t-classes. NG's telemetry.py re-exports this (``from cognition.at_classifier import CLASSES``).
CLASSES = ("semantic", "procedural", "episodic", "prospective")

# --- fine-grained trajectory taxonomy -> canonical t-class (stored for provenance) --------------
TRAJECTORY_TO_TCLASS: Dict[str, str] = {
    "procedural": "procedural", "problem-solving": "procedural", "multi-step": "procedural",
    "debugging": "procedural", "verification": "procedural", "tool-use": "procedural",
    "retrieval": "semantic", "definition": "semantic", "explanatory": "semantic",
    "design": "semantic", "decision": "prospective", "planning": "prospective",
    "ideation": "prospective", "reflection": "episodic", "event": "episodic",
}

_PRIOR = 0.08                          # uniform floor: keeps posteriors non-degenerate

# --- surface cues (used for raw text, and as a secondary signal for agent prose) ----------------
_QUESTION = re.compile(r"\?\s*$|^\s*(what|why|how|when|where|which|who|is|are|can|could|does|do|"
                       r"should|would)\b", re.I)
_IMPERATIVE = re.compile(r"^\s*(run|build|use|add|set|open|push|call|install|create|write|"
                         r"configure|deploy|migrate|update|remove|check|verify|ensure|fix|refactor|"
                         r"commit|draft|send|apply|enable|disable|rename|move|delete|test|pull|"
                         r"merge|rebase|scaffold|wire|route)\b", re.I)
_PLAN = re.compile(r"\b(remember to|next time|going forward|todo|to-do|will |plan to|later|"
                   r"need to|follow[- ]up|should (also |then )?|we'll)\b", re.I)
_EPISODIC = re.compile(r"\b(yesterday|today|earlier|on \w+day|last (week|time|run)|"
                       r"we (did|saw|hit|found|ran|tried)|initially|previously|first run)\b", re.I)
_DEBUG = re.compile(r"\b(error|traceback|exception|stack ?trace|failed|failure|broke|broken|bug|"
                    r"crash|stderr|non-?zero exit|regression)\b", re.I)
_REFLECT = re.compile(r"\b(in retrospect|lesson|should have|turned out|realized|realised|mistake|"
                      r"gotcha|caveat|failures? and how|do differently)\b", re.I)
_DESIGN = re.compile(r"\b(architecture|design|approach|trade-?off|because|the reason|policy|"
                     r"contract|invariant|semantics|workflow)\b", re.I)
# DECLARATIVE PROCEDURE / POLICY cues — the gap the old matcher missed: most operational procedures
# in doc prose are phrased as rules or requirements, not sentence-initial imperatives ("Cancellations
# REQUIRE verifying…", "Gift notes ARE ADDED via…", "For address changes, UPDATE the order"). These
# fire mid-sentence and carry procedural mass so an SOP does not default to 'semantic'.
_PROC_POLICY = re.compile(r"\b(require[sd]?|required|must|need(s)? to|has to|have to|ensure|"
                          r"verif(y|ies|ied)|confirm|validate|re-?validate|make sure|not eligible|"
                          r"only (if|when|for|on)|before (you |the )?\w+ing?)\b", re.I)
_PROC_ACTION = re.compile(r"\b(update[sd]?|configure[sd]?|rotate[sd]?|release[sd]?|appl(y|ies|ied)|"
                          r"add(ed|s)?|create[sd]?|issue[sd]?|process(ed|es)?|wrap(ped)?|route[sd]?|"
                          r"send|draft|purchase|scan|look ?up|set up|store[sd]?|install|deploy|"
                          r"enable|disable|hold|re-?ship|reship)\b", re.I)
_PROC_SEQ = re.compile(r"(^|\W)(before|after|then|first,|next,|finally,|"
                       r"when [^,]+,|for [a-z][a-z ]+,|if [^,]+,)", re.I)


def _empty() -> Dict[str, float]:
    return {c: _PRIOR for c in CLASSES}


def _norm(p: Dict[str, float]) -> Dict[str, float]:
    total = sum(max(0.0, p.get(c, 0.0)) for c in CLASSES)
    if total <= 0:
        return {"semantic": 1.0, "procedural": 0.0, "episodic": 0.0, "prospective": 0.0}
    return {c: max(0.0, p.get(c, 0.0)) / total for c in CLASSES}


def to_posterior(hard_class: Optional[str]) -> Dict[str, float]:
    """One-hot posterior from a legacy hard class (back-compat: flag-off path)."""
    c = (hard_class or "semantic").strip().lower()
    if c not in CLASSES:
        c = "semantic"
    return {k: (1.0 if k == c else 0.0) for k in CLASSES}


def argmax(post: Dict[str, float]) -> str:
    """Canonical hard class = argmax, deterministic tie-break by CLASSES order
    (procedural-first among non-semantic, to mirror engram._majority_class's intent)."""
    order = {"procedural": 3, "prospective": 2, "episodic": 1, "semantic": 0}
    return max(CLASSES, key=lambda c: (post.get(c, 0.0), order[c]))


def entropy(post: Dict[str, float]) -> float:
    """Shannon entropy in bits (0 = certain, 2 = uniform over 4)."""
    import math
    p = _norm(post)
    return -sum(v * math.log2(v) for v in p.values() if v > 0)


# --------------------------------------------------------------------------- the classifier
def _cue_scores(text: str, base: Dict[str, float], w: float = 1.0) -> None:
    """Add surface-cue mass to `base` in place (shared by raw text and agent prose)."""
    t = text or ""
    if _REFLECT.search(t):
        base["episodic"] += 1.2 * w
    if _EPISODIC.search(t):
        base["episodic"] += 1.0 * w
    if _DEBUG.search(t):
        base["procedural"] += 0.8 * w      # a debugging trajectory yields a how-to-ish memory
        base["episodic"] += 0.4 * w
    planning = bool(_PLAN.search(t))
    if planning:
        base["prospective"] += 1.7 * w      # a forward commitment outweighs an assistant's procedural lean
    if _IMPERATIVE.match(t):
        base["procedural"] += 1.1 * w
    # Declarative procedures/policies (mid-sentence) — an SOP phrased as a rule, not an imperative.
    # GATED on `not planning`: a FUTURE commitment that happens to name an action ("we will hold the
    # shipment") is prospective, not a standing procedure, so the policy/action cues must not override.
    if not planning and _PROC_POLICY.search(t):
        base["procedural"] += 1.3 * w      # deontic/requirement ("require", "must", "only when")
    if not planning and _PROC_ACTION.search(t):
        base["procedural"] += 0.9 * w      # an action verb on an object ("update the order")
    if _PROC_SEQ.search(t):
        base["procedural"] += 0.6 * w      # sequencing / conditional connective ("before", "when …,")
    if _QUESTION.search(t):
        base["semantic"] += 0.8 * w        # a question is a retrieval/inquiry -> semantic memory
    if _DESIGN.search(t):
        base["semantic"] += 0.5 * w


def _agent_trajectory_posterior(text: str, frame: dict) -> Dict[str, float]:
    """Posterior from a Codex/agent-rollout node's STRUCTURE + telemetry."""
    s = _empty()
    role = str(frame.get("role", "") or "").lower()
    tools = frame.get("tools") or []
    if role == "tool" or tools:
        s["procedural"] += 2.2            # a tool invocation is procedural structurally
    elif role == "session":
        s["episodic"] += 2.0              # a session-context node is episodic (a run event)
    elif role == "user":
        # the user's exp-node: a request (procedural) or a question (retrieval/semantic)
        s["procedural"] += 0.7
        s["semantic"] += 0.7
    elif role == "assistant":
        s["procedural"] += 1.0            # the agent narrating what it did (cues can override)
    # structural signal is primary; surface cues refine (lower weight)
    _cue_scores(text, s, w=0.9)
    return _norm(s)


def _raw_posterior(text: str, frame: dict) -> Dict[str, float]:
    """Posterior for raw files (doc/email/code/config) — soft surface cues, never a hard default."""
    s = _empty()
    modality = str(frame.get("modality", "") or "").lower()
    if modality in ("code", "config"):
        s["procedural"] += 1.6            # code/config is how-to-shaped
    else:
        s["semantic"] += 0.9              # prose defaults toward semantic, but only softly
    _cue_scores(text, s, w=1.0)
    return _norm(s)


def class_posterior(text: str, frame: Optional[dict] = None) -> Dict[str, float]:
    """A normalized posterior over the four t-classes from (text, frame).
    Deterministic. Agent-trajectory nodes are typed by structure+telemetry; everything else by
    soft surface cues over a uniform prior."""
    frame = frame or {}
    modality = str(frame.get("modality", "") or "").lower()
    if modality == "agent-trajectory":
        return _agent_trajectory_posterior(text or "", frame)
    return _raw_posterior(text or "", frame)


def trajectory_class(text: str, frame: Optional[dict] = None) -> str:
    """Fine-grained trajectory label (provenance/analytics only). Deterministic; maps into a
    canonical t-class via TRAJECTORY_TO_TCLASS. Best-effort — the pipeline keys on the posterior,
    not on this string."""
    frame = frame or {}
    t = text or ""
    role = str(frame.get("role", "") or "").lower()
    tools = frame.get("tools") or []
    if _DEBUG.search(t):
        return "debugging"
    if _REFLECT.search(t):
        return "reflection"
    if _PLAN.search(t):
        return "planning"
    if role == "tool" or tools:
        return "tool-use"
    if role == "session":
        return "event"
    if _QUESTION.search(t):
        return "retrieval"
    if _IMPERATIVE.match(t):
        return "procedural"
    if _DESIGN.search(t):
        return "design"
    return "explanatory"
