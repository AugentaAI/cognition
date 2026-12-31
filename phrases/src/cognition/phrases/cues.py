"""Candidate spans for the model-labelled types, found by cue words.

The decision model returns probabilities, never text, so it cannot point at a phrase. These cues
propose the phrases; the model decides which type, if any, each one expresses. A cue only HINTS a
type, and one word can hint several ("need to" is both an intent and a constraint).

The commitment, causal, constraint and action vocabularies extend
`cognition.at_classifier.classify` (``_PLAN``, ``_DESIGN``, ``_PROC_POLICY``, ``_PROC_ACTION``),
vendored rather than imported so the two can change for their own reasons.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

#: More candidates than this per claim cost question tokens without adding labels: claims are one
#: sentence of 15-50 words.
MAX_CANDIDATES = 8


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    raw: str
    hints: Tuple[str, ...]


def _words(*alternatives: str) -> str:
    return r"\b(?:" + "|".join(alternatives) + r")\b"


#: (types hinted, pattern), in the order candidates are kept when there are too many.
_CUES: Sequence[Tuple[Tuple[str, ...], "re.Pattern[str]"]] = [
    (("constraint",), re.compile(_words(
        r"must(?: not)?", r"mustn't", r"never", r"always", r"only (?:if|when|for|after|before|on)",
        r"unless", r"requires?", r"required", r"at (?:most|least)", r"no more than",
        r"cannot", r"can't", r"can not", r"do not", r"don't", r"should not", r"shouldn't",
        r"may not", r"forbidden", r"mandatory", r"limited to", r"capped at", r"not allowed",
        r"has to", r"have to"), re.I)),
    (("causal",), re.compile(_words(
        r"because(?: of)?", r"due to", r"so that", r"therefore", r"thus", r"hence",
        r"as a result", r"caus(?:e|es|ed|ing)", r"led to", r"leads? to", r"results? in",
        r"resulted in", r"resulting in", r"which means", r"meaning", r"in order to",
        r"the reason", r"owing to", r"thanks to", r"triggered by", r"since"), re.I)),
    (("intent", "constraint"), re.compile(_words(r"needs? to"), re.I)),
    (("intent",), re.compile(_words(
        r"will", r"won't", r"we'll", r"i'll", r"plans? to", r"planned to", r"planning to",
        r"going to", r"intends? to", r"aims? to", r"next steps?", r"todo", r"to-do",
        r"follow[- ]up", r"remember to", r"should", r"on approval", r"proposes? to",
        r"wants? to", r"later"), re.I)),
    (("state",), re.compile(
        r"\b(?:is|are|was|were|remains?|remained|stays?|stayed|became|becomes|left)\s+(?:still\s+|now\s+|not\s+)?"
        r"(?:failing|passing|broken|down|up|healthy|unhealthy|blocked|stuck|pending|stale|empty|"
        r"idle|running|stopped|enabled|disabled|green|red|flaky|degraded|ready|live|merged|open|"
        r"closed|missing|dead|fixed|resolved|deprecated|retired|off|on|unchanged|in progress)\b"
        r"|" + _words(r"passed", r"passes", r"failed", r"fails", r"succeeded", r"timed out",
                      r"crashed", r"OOM(?:ed|-?killed)?", r"errored", r"returns? [45]\d\d",
                      r"works", r"worked"), re.I)),
    (("certainty",), re.compile(_words(
        r"likely", r"unlikely", r"probably", r"possibly", r"perhaps", r"maybe", r"may", r"might",
        r"could", r"appears? to", r"seems? to", r"suggests?", r"suggested", r"presumably",
        r"apparently", r"unclear", r"uncertain", r"not sure", r"unknown", r"confirm(?:s|ed)?",
        r"verified", r"verif(?:y|ies)", r"proves?", r"proven", r"measured", r"definitely",
        r"certainly", r"clearly", r"guess(?:ed)?", r"hypothes(?:is|es|ized?)", r"assum(?:e|es|ed)",
        r"estimated?", r"roughly", r"approximately"), re.I)),
    (("action",), re.compile(_words(
        r"ran", r"reran", r"created", r"updated", r"added", r"removed", r"deleted", r"fixed",
        r"merged", r"deployed", r"migrated", r"reverted", r"refactored", r"renamed", r"installed",
        r"configured", r"opened", r"closed", r"reviewed", r"tested", r"released", r"rolled back",
        r"started", r"stopped", r"restarted", r"enabled", r"disabled", r"applied", r"edited",
        r"wrote", r"located", r"found", r"benchmarked", r"committed", r"pushed", r"rebased",
        r"replaced", r"implemented", r"built", r"rebuilt", r"upgraded", r"downgraded", r"pinned",
        r"bumped", r"filed", r"published", r"shipped", r"scheduled", r"triggered", r"killed",
        r"scaled", r"provisioned", r"rotated", r"dropped", r"backfilled", r"decided", r"chose",
        r"outage", r"incident", r"regression", r"rollout", r"rollback", r"migration",
        r"deployment"), re.I)),
    (("certainty",), re.compile(_words(r"not", r"no longer", r"none", r"without", r"neither",
                                       r"nor", r"\w+n't"), re.I)),
]


def candidates(text: str, taken: Iterable[Tuple[int, int]] = ()) -> List[Candidate]:
    """Cue spans in ``text``, at most `MAX_CANDIDATES`, in text order.

    ``taken`` are spans the rule pass already typed (``since 2026-09-28`` is time, not cause), and
    any cue overlapping one is dropped. Of two overlapping cues, the one from the earlier `_CUES`
    entry stays; the same span hinted twice keeps both hints.
    """
    blocked = list(taken)
    by_span = {}
    for hints, pattern in _CUES:
        for m in pattern.finditer(text):
            span = (m.start(), m.end())
            if any(span[0] < b[1] and b[0] < span[1] for b in blocked):
                continue
            if span in by_span:
                existing = by_span[span]
                merged = existing.hints + tuple(h for h in hints if h not in existing.hints)
                by_span[span] = Candidate(span[0], span[1], existing.raw, merged)
                continue
            if any(span[0] < c.end and c.start < span[1] for c in by_span.values()):
                continue
            by_span[span] = Candidate(span[0], span[1], m.group(0), hints)
    kept = list(by_span.values())[:MAX_CANDIDATES]    # insertion order is `_CUES` priority
    return sorted(kept, key=lambda c: (c.start, c.end))
