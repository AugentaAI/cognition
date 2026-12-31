"""``cognition.phrases``: typed phrases in experience-node claims.

Ten types. The rule pass finds identifiers, times, quantities and locations deterministically;
the decision model labels actions, states, intents, constraints, causal links and certainty,
choosing among cue spans the rule pass proposes. Values are normalized for lookup.
"""
from .annotate import (Decision, Thresholds, annotate_rule, candidates, model_request,
                       rows_from_decision, with_ordinals)
from .questions import QUESTIONS_VERSION
from .types import (MODEL_TYPES, RULE_TYPES, RULE_VERSION, SOURCES, TYPES, Phrase, owner)

__all__ = [
    "Decision",
    "MODEL_TYPES",
    "Phrase",
    "QUESTIONS_VERSION",
    "RULE_TYPES",
    "RULE_VERSION",
    "SOURCES",
    "TYPES",
    "Thresholds",
    "annotate_rule",
    "candidates",
    "model_request",
    "owner",
    "rows_from_decision",
    "with_ordinals",
]
