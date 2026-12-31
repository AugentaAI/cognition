"""The ten phrase types, which pass owns each, and the record both passes produce."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Optional, Tuple

#: Found by the deterministic rule pass. Values can be read off the text itself.
RULE_TYPES: Tuple[str, ...] = ("identifier", "time", "quantity", "location")
#: Labelled by the decision model, choosing among candidate spans the rule pass proposes.
MODEL_TYPES: Tuple[str, ...] = ("action", "state", "intent", "constraint", "causal", "certainty")
TYPES: Tuple[str, ...] = RULE_TYPES + MODEL_TYPES

SOURCES: Tuple[str, ...] = ("rule", "model")

#: Bumped whenever the rule pass would produce different rows for the same text. A coverage row
#: whose version differs is re-annotated by the operator CLI.
RULE_VERSION = "rule-v2"

#: Longest `value_norm` / `value_raw` stored. Longer values are truncated, never refused.
MAX_VALUE_CHARS = 512


def owner(phrase_type: str) -> str:
    """The pass that owns ``phrase_type``: its coverage row is the one tri-state reads."""
    if phrase_type in RULE_TYPES:
        return "rule"
    if phrase_type in MODEL_TYPES:
        return "model"
    raise ValueError(f"unknown phrase type {phrase_type!r}")


@dataclass(frozen=True)
class Phrase:
    """One typed phrase in one node's claim text.

    ``start``/``end`` are code-point offsets into the text (Python ``str`` indices, which is also
    what PostgreSQL's ``substr`` counts), so ``text[start:end] == value_raw``. Both are ``None``
    for a claim-level label the model gave without a matching span.

    ``priority`` only orders overlap resolution inside the rule pass and is never stored.
    """

    type: str
    value_norm: str
    source: str
    confidence: float
    start: Optional[int] = None
    end: Optional[int] = None
    value_raw: Optional[str] = None
    num_value: Optional[float] = None
    unit: Optional[str] = None
    t_from: Optional[datetime] = None
    t_to: Optional[datetime] = None
    priority: int = 0

    def __post_init__(self) -> None:
        if self.type not in TYPES:
            raise ValueError(f"unknown phrase type {self.type!r}")
        if self.source not in SOURCES:
            raise ValueError(f"unknown phrase source {self.source!r}")
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError(f"confidence must be in (0, 1], got {self.confidence!r}")
        if (self.start is None) != (self.end is None):
            raise ValueError("a span needs both start and end, or neither")
        if self.start is not None and not 0 <= self.start < self.end:
            raise ValueError(f"empty or inverted span {self.start}..{self.end}")
        if self.t_from is not None and self.t_to is not None and not self.t_from < self.t_to:
            raise ValueError(f"time interval {self.t_from}..{self.t_to} is empty")
        if not self.value_norm:
            raise ValueError("value_norm must be non-empty")

    @property
    def span(self) -> Optional[Tuple[int, int]]:
        return None if self.start is None else (self.start, self.end)

    def overlaps(self, other: "Phrase") -> bool:
        return (self.start is not None and other.start is not None
                and self.start < other.end and other.start < self.end)

    def clipped(self) -> "Phrase":
        """This phrase with its stored strings capped at `MAX_VALUE_CHARS`."""
        raw = self.value_raw[:MAX_VALUE_CHARS] if self.value_raw else self.value_raw
        return replace(self, value_norm=self.value_norm[:MAX_VALUE_CHARS], value_raw=raw)


def sort_key(phrase: Phrase):
    """The order ordinals are assigned in: by position, claim-level labels last, then by value."""
    start = phrase.start if phrase.start is not None else 1 << 30
    end = phrase.end if phrase.end is not None else 1 << 30
    return (start, end, TYPES.index(phrase.type), phrase.value_norm)
