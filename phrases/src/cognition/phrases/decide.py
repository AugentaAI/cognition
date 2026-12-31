"""Decision-model answers -> model-pass phrases, and the types the model abstained on.

PRESENCE COMES FROM ``has_<type>`` ALONE, read through an abstain band:

- ``p >= present``: the claim expresses the type; it gets rows.
- ``p <= absent``: it does not; no rows, and coverage records a mismatch for that type.
- in between: unknown. The type goes in ``unknown_types`` so a reader never mistakes the
  model's abstention for a "no".

A present type gets one row per cue span whose own ``cand_<i>`` answer picked that type with
probability ``>= candidate``. If none did, it gets one claim-level row with no span. The row's
``value_norm`` is ``<type>:<sub-label>``, or ``<type>:unspecified`` when the sub-label answer is
less sure than ``sublabel``.

A type in `questions.ALWAYS_PRESENT` (certainty) has no ``has_`` question: it is present when its
``kind_`` answer is at least ``sublabel`` sure, and unknown otherwise. It is never a mismatch.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Mapping, Sequence, Tuple

from . import normalize
from .cues import Candidate
from .questions import type_questions
from .types import Phrase


@dataclass(frozen=True)
class Thresholds:
    present: float = 0.65
    absent: float = 0.35
    sublabel: float = 0.5
    candidate: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.absent < self.present <= 1.0:
            raise ValueError(f"need 0 <= absent < present <= 1, got {self.absent}, {self.present}")


@dataclass(frozen=True)
class Decision:
    phrases: Tuple[Phrase, ...]
    unknown_types: Tuple[str, ...]
    present_types: Tuple[str, ...] = field(default=())


def _clamp(p: float) -> float:
    return min(1.0, max(p, 1e-6))


def rows_from_decision(claim: str, cands: Sequence[Candidate],
                       answers: Mapping[str, Mapping], thresholds: Thresholds = Thresholds()
                       ) -> Decision:
    """Turn validated decision model ``answers`` for ``claim`` into phrases.

    ``answers`` must answer every question `questions.build` asked (`SystemOneClient.decide`
    guarantees it); a missing answer here is a programming error and raises ``KeyError``.
    """
    phrases: List[Phrase] = []
    unknown: List[str] = []
    present: List[str] = []
    for t, has_q, kind_q in type_questions():
        kind = answers[kind_q]
        kind_p = float(kind["probabilities"][kind["choice"]])
        if has_q is None:
            if kind_p < thresholds.sublabel:
                unknown.append(t)
                continue
            p, sub = kind_p, kind["choice"]
        else:
            p = float(answers[has_q]["noul"])
            if p <= thresholds.absent:
                continue
            if p < thresholds.present:
                unknown.append(t)
                continue
            sub = kind["choice"] if kind_p >= thresholds.sublabel else "unspecified"
        present.append(t)
        value = normalize.label(t, sub)
        spans = []
        for i, cand in enumerate(cands):
            answer = answers[f"cand_{i}"]
            if answer["choice"] == t and answer["probabilities"][t] >= thresholds.candidate:
                spans.append((cand, answer["probabilities"][t]))
        if spans:
            for cand, cp in spans:
                phrases.append(Phrase(type=t, value_norm=value, source="model",
                                      confidence=_clamp(cp), start=cand.start, end=cand.end,
                                      value_raw=claim[cand.start:cand.end]))
        else:
            phrases.append(Phrase(type=t, value_norm=value, source="model", confidence=_clamp(p)))
    return Decision(tuple(phrases), tuple(unknown), tuple(present))
