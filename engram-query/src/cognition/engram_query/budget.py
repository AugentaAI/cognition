"""Token budgets for the answer prompt and context payload.

The character-based estimate is deliberately conservative. A known provider
window minus the output reserve caps the answer input budget. If the model
window is unknown, specify RECALL_ANSWER_INPUT_BUDGET or handle the absence
of a budget explicitly."""
from __future__ import annotations

import math
from typing import Optional

from cognition.llm_transport import chat_policy

MODEL_WINDOWS = {
    ("nvidia/nemotron-3.5-lightning", "coreweave"): 262_144,
    ("nvidia/nemotron-3.5-lightning", "deepinfra"): 262_144,
    ("nvidia/nemotron-3.5-lightning", "io-net"): 262_144,
}

#: Tokens left for the model's own output, reasoning included.
OUTPUT_RESERVE = 32_768

#: What an answer prompt fills to unless `RECALL_ANSWER_INPUT_BUDGET` says otherwise.
DEFAULT_ANSWER_FILL = 32_000

#: The operator's explicit answer budget. Required for a model `MODEL_WINDOWS` does not know.
ANSWER_BUDGET_ENV = "RECALL_ANSWER_INPUT_BUDGET"

#: Context-mode budgets, in estimated tokens of the text a caller injects (the engram summary and
#: the notes' text). The bounds keep a caller from asking for nothing or for a whole engram.
CONTEXT_MIN_BUDGET = 100
CONTEXT_MAX_BUDGET = 8_000
CONTEXT_DEFAULT_BUDGET = 6_000
CONTEXT_AUTO_DEFAULT_BUDGET = 1_500

_CHARS_PER_TOKEN = 3.0
_MARGIN = 1.10


class BudgetUnavailable(ValueError):
    """No known window for this model and provider, and no explicit budget was configured."""


def estimate_tokens(text: str) -> int:
    """A conservative token estimate for `text`: characters / 3, plus 10%. See the module
    docstring for why it errs high."""
    if not text:
        return 0
    return math.ceil(len(text) / _CHARS_PER_TOKEN * _MARGIN)


def provider_pin(endpoint: str, model: str) -> Optional[str]:
    """The one provider a request to `model` at `endpoint` is pinned to, or None when it is free
    to route. Read off `chat_policy`'s own output so the budget and the request agree."""
    provider = chat_policy(endpoint, "omit", model=model).get("provider") or {}
    only = provider.get("only") or []
    pinned = len(only) == 1 and provider.get("allow_fallbacks") is False
    return only[0] if pinned else None


def _positive_int(raw, setting: str) -> Optional[int]:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        value = int(str(raw).strip())
    except ValueError:
        raise BudgetUnavailable(f"{setting} must be a positive integer (got {raw!r})") from None
    if value <= 0:
        raise BudgetUnavailable(f"{setting} must be a positive integer (got {raw!r})")
    return value


def answer_input_budget(endpoint: str, model: str, *, configured=None,
                        required: bool = True) -> Optional[int]:
    """The answer prompt's input budget, in estimated tokens.

    `configured` is the operator's `RECALL_ANSWER_INPUT_BUDGET` (or None). For a known model it
    replaces `DEFAULT_ANSWER_FILL` and is clamped to the ceiling; for an unknown one it is the
    only way to get a budget at all, and its absence raises `BudgetUnavailable` -- or returns
    None under `required=False`, for a caller that does not render a budgeted prompt.

    A MALFORMED `configured` raises either way: that is a misconfiguration and not an absence.
    """
    explicit = _positive_int(configured, ANSWER_BUDGET_ENV)
    pin = provider_pin(endpoint, model)
    allowed = (chat_policy(endpoint, "omit", model=model).get("provider") or {}).get("only") or []
    windows = [MODEL_WINDOWS.get((model, provider)) for provider in allowed]
    # `only` remains a closed allowlist even when remote fallback is enabled. Every allowed
    # route must have a known limit; one unknown provider must not silently remove the bound.
    window = min(windows) if windows and all(value is not None for value in windows) else None
    if window is None:
        if explicit is None:
            if not required:
                return None
            raise BudgetUnavailable(
                f"no known context window for model {model!r} via "
                f"{'provider ' + repr(pin) if pin else 'an unpinned route'}; set "
                f"{ANSWER_BUDGET_ENV} to the input budget this model can accept")
        return explicit
    ceiling = window - OUTPUT_RESERVE
    return min(explicit if explicit is not None else DEFAULT_ANSWER_FILL, ceiling)


def context_budget_tokens(requested: Optional[int] = None, *, origin: str = "manual") -> int:
    """A context-mode budget: the caller's `requested`, clamped to the allowed range, or the
    default for `origin` (`auto` or `manual`) when the caller sent none."""
    if requested is None:
        return CONTEXT_AUTO_DEFAULT_BUDGET if origin == "auto" else CONTEXT_DEFAULT_BUDGET
    return max(CONTEXT_MIN_BUDGET, min(CONTEXT_MAX_BUDGET, int(requested)))
