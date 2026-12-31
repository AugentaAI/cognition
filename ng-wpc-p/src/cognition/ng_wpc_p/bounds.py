"""Limit reference context while keeping the source span intact."""
from typing import Sequence

CONTEXT_ENTRY, CONTEXT_TOTAL = 800, 8000
MARKER = " [... {n} chars omitted ...] "


def bound_text(text: str, head: int, tail: int) -> str:
    if head < 0 or tail < 0:
        raise ValueError("text bounds must be nonnegative")
    if len(text) <= head + tail:
        return text
    return text[:head] + MARKER.format(n=len(text) - head - tail) + (text[-tail:] if tail else "")


def fit_text(text: str, limit: int, *, tail: int = 0) -> str:
    """Fit a hard total budget, including the omission marker."""
    if len(text) <= limit:
        return text
    marker_size = len(MARKER.format(n=len(text)))
    if limit < marker_size:
        return ""
    available = limit - marker_size
    kept_tail = min(tail, available)
    return bound_text(text, available - kept_tail, kept_tail)


def nearest_context(texts: Sequence[str], index: int) -> list[str]:
    context = []
    remaining = CONTEXT_TOTAL
    for j in sorted(range(len(texts)), key=lambda j: (abs(j - index), j)):
        if j == index or not texts[j]:
            continue
        entry = fit_text(texts[j], min(CONTEXT_ENTRY, remaining))
        if not entry:
            break
        context.append(entry)
        remaining -= len(entry)
    return context
