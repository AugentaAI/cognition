"""The two passes over one claim, and the ordinals rows are stored under.

`annotate_rule` is pure and needs only the text and its anchor. The model pass is split so this
package never makes a network call: `model_request` builds the decision model request, the caller
sends it (``SystemOneClient.decide``), and `rows_from_decision` reads the answers.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import cues, questions
from .decide import Decision, Thresholds, rows_from_decision
from .extract import identifiers, location, quantity, times
from .types import Phrase, sort_key

__all__ = ["annotate_rule", "candidates", "model_request", "rows_from_decision", "with_ordinals",
           "Decision", "Thresholds"]


def _resolve(found: List[Phrase]) -> List[Phrase]:
    """Non-overlapping phrases, longest first, ``priority`` breaking ties.

    Phrases sharing one exact span AND type travel together (a path and its ``file:`` alias, a URL
    and its ``host:``), so a group is accepted or dropped whole.
    """
    groups: Dict[Tuple[int, int, str], List[Phrase]] = {}
    for p in found:
        groups.setdefault((p.start, p.end, p.type), []).append(p)
    order = sorted(groups.items(),
                   key=lambda kv: (-(kv[0][1] - kv[0][0]), min(p.priority for p in kv[1]),
                                   kv[0][0]))
    kept: List[Tuple[int, int]] = []
    out: List[Phrase] = []
    for (start, end, _), members in order:
        if any(start < e and s < end for s, e in kept):
            continue
        kept.append((start, end))
        seen = set()
        for p in sorted(members, key=lambda p: (p.priority, p.value_norm)):
            if p.value_norm not in seen:
                seen.add(p.value_norm)
                out.append(p)
    return sorted(out, key=sort_key)


def annotate_rule(text: str, anchor=None, tz=None) -> List[Phrase]:
    """Identifier, time, quantity and location phrases in ``text``.

    ``anchor`` is the claim's capture time (a datetime or an ISO-8601 string); relative time words
    resolve against it, and without it they are skipped. ``tz`` (a ``tzinfo``, UTC when omitted)
    is whose calendar a day or month is in: a claim is annotated in UTC, a recall question in the
    asker's zone (`times`).
    """
    if not text:
        return []
    found = (identifiers.extract(text) + location.extract(text)
             + times.extract(text, anchor, tz) + quantity.extract(text))
    return [p.clipped() for p in _resolve(found)]


def candidates(text: str, rule_phrases: Iterable[Phrase] = ()) -> List[cues.Candidate]:
    """Cue spans for the model pass, skipping anything the rule pass already typed."""
    return cues.candidates(text, [p.span for p in rule_phrases if p.span is not None])


def model_request(text: str, rule_phrases: Iterable[Phrase] = (), *,
                  excerpt: Optional[str] = None):
    """``(state, question_map, candidates)`` for one decision model call about ``text``."""
    cands = candidates(text, rule_phrases)
    return questions.state_text(text, excerpt), questions.build(text, cands), cands


def with_ordinals(phrases: Sequence[Phrase]) -> List[Tuple[int, Phrase]]:
    """``(ordinal, phrase)`` in storage order. Ordinals are per node and per pass, from 0."""
    return list(enumerate(sorted(phrases, key=sort_key)))
