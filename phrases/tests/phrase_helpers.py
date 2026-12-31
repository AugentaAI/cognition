"""Shared helpers. Every test reads the rule pass through `annotate_rule`, so overlap resolution
is always in play."""
from __future__ import annotations

from datetime import datetime, timezone

from cognition.phrases import annotate_rule

#: A Friday. Relative expressions in these tests resolve against it.
ANCHOR = datetime(2026, 10, 9, 15, 30, tzinfo=timezone.utc)


def values(text, anchor=ANCHOR, phrase_type=None):
    return [p.value_norm for p in annotate_rule(text, anchor)
            if phrase_type is None or p.type == phrase_type]
