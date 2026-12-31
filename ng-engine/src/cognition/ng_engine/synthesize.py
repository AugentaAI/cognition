"""NG — non-naive fallback synthesis: a composed EXTRACTIVE summary for an engram.

Today an engram's summary is the verbatim text of its single core (medoid) node
(engram.py). When that node is a greeting, a bare tool echo, or a trivial fragment, the engram
reads as hodgepodge even though the membrane holds real signal.

This module composes a summary from the membrane's MOST INFORMATIVE members instead of one medoid,
while staying strictly EXTRACTIVE (it only selects and concatenates members' verbatim text — it
never invents content, preserving NG's no-fabrication guarantee). It is the deterministic FLOOR:
the optional LLM refiner still layers on top when enabled, but even with no model the engram is a
sensible statement of what the membrane is about.

Pure and deterministic in (member texts, weights).
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,}")
_STOP = set("the and for that this with from have has was were are but not you your our their they "
            "will can may would should into over under then when where which who what how why our "
            "i'm i'll it's we're now ok okay yes no thanks thank hi hello hey".split())

# boilerplate / low-signal shapes that should never BE the engram on their own
_TRIVIAL_PATTERNS = [
    re.compile(r"^\s*(hi|hello|hey|thanks|thank you|got it|ok|okay|sure|done|great|perfect)\b", re.I),
    re.compile(r"^\s*(agent session|used [a-z0-9_.-]+:?\s*$)", re.I),      # bare session/tool echo
    re.compile(r"^\s*[-*\d.]+\s*$"),                                        # bullet/number only
    re.compile(r"«redacted-secret»"),                                      # a redacted-only line
]


def _content_tokens(text: str) -> List[str]:
    return [w for w in _TOKEN.findall((text or "").lower()) if w not in _STOP]


def informativeness(text: str) -> float:
    """Distinct content-token count, lightly saturating — rewards substance, not length."""
    import math
    n = len(set(_content_tokens(text)))
    return math.log1p(n)


def is_trivial(text: str) -> bool:
    """A node that carries no standalone engram value (greeting, bare echo, boilerplate, or too few
    content tokens). Such nodes may still belong to the membrane; they just shouldn't headline it."""
    s = (text or "").strip()
    if len(set(_content_tokens(s))) < 3:
        return True
    for pat in _TRIVIAL_PATTERNS:
        if pat.search(s):
            return True
    return False


def _norm_key(text: str) -> str:
    return " ".join(_content_tokens(text))[:200]


def compose_summary(member_ids: Sequence[str], core_id: str, text_of: Dict[str, str],
                    weight_of: Optional[Dict[str, float]] = None, k: int = 3,
                    max_chars: int = 600) -> str:
    """Compose an engram summary from its top-k informative, non-trivial members (extractive).

    Ranking: salience weight (heat/centrality, if given) × informativeness. Trivial/boilerplate
    members are dropped from the HEADLINE selection (not from the membrane). Near-duplicate texts
    collapse. The core node leads when it is itself informative; otherwise the strongest informative
    member leads, so the engram never reduces to a trivial medoid. Falls back to the core text (then
    any member) if everything is trivial — never returns empty."""
    weight_of = weight_of or {}
    texts = {m: (text_of.get(m) or "").strip() for m in member_ids}

    def score(m: str) -> float:
        return (weight_of.get(m, 0.0) + 1.0) * informativeness(texts.get(m, ""))

    ranked = sorted((m for m in member_ids if texts.get(m)),
                    key=lambda m: (-score(m), m))
    informative = [m for m in ranked if not is_trivial(texts[m])]

    picks: List[str] = []
    seen_keys = set()
    # lead with the core if it carries signal, else the top informative member
    lead_order = ([core_id] if (core_id in texts and not is_trivial(texts.get(core_id, ""))) else []) \
        + [m for m in informative if m != core_id]
    for m in lead_order:
        txt = texts.get(m, "")
        key = _norm_key(txt)
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        picks.append(txt)
        if len(picks) >= max(1, k):
            break

    if not picks:                                    # everything trivial: keep the old floor
        picks = [texts.get(core_id) or next((texts[m] for m in member_ids if texts.get(m)), core_id)]

    summary = " · ".join(picks)
    if len(summary) > max_chars:
        summary = summary[:max_chars].rsplit(" ", 1)[0].rstrip() + " …"
    return summary
