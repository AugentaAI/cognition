"""Restore hyphens in identifiers copied from the supplied evidence.

A model may substitute a typographic dash such as U+2011. Replace it with
an ASCII hyphen only where the corresponding token occurs in the context.
This preserves prose punctuation and identifiers originally written with
typographic dashes.
"""
from __future__ import annotations

import re

#: What a model substitutes for ASCII hyphen-minus: U+2010 HYPHEN through U+2015 HORIZONTAL BAR,
#: U+2212 MINUS SIGN, U+FE63 SMALL HYPHEN-MINUS and U+FF0D FULLWIDTH HYPHEN-MINUS.
TYPOGRAPHIC_DASHES = "‐‑‒–—―−﹣－"

_DASH = f"[-{TYPOGRAPHIC_DASHES}]"
#: Word runs joined by dashes of either kind, plus up to two leading dashes for a `--flag`. A dash
#: standing between spaces is not part of any run.
_RUN = re.compile(rf"(?<!\w){_DASH}{{0,2}}\w+(?:{_DASH}\w+)*")
_SEPARATOR = re.compile(rf"({_DASH})")
_WORD = re.compile(r"\w")


def _occurs_as_token(spelling: str, context: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(spelling)}(?!\w)", context) is not None


def _restore_run(run: str, context: str) -> str:
    if not any(c in TYPOGRAPHIC_DASHES for c in run):
        return run
    parts = _SEPARATOR.split(run)
    segments, separators = parts[0::2], parts[1::2]
    restore = [False] * len(separators)
    i = 0
    while i < len(separators):
        # The LONGEST window starting at segment `i` that holds a typographic dash and whose
        # ASCII spelling the context contains, so `panel‑blue‑01‑based` restores the identifier
        # and leaves the model's own `‑based` suffix as it wrote it. The next window may start
        # on this one's last segment: windows share segments, never dashes, so `api‑v2‑beta`
        # is restored whole when the context spells `api-v2` and `v2-beta` apart.
        for j in range(len(segments) - 1, i, -1):
            spelling = "-".join(segments[i:j + 1])
            if (any(s != "-" for s in separators[i:j]) and _WORD.search(spelling)
                    and _occurs_as_token(spelling, context)):
                restore[i:j] = [True] * (j - i)
                i = j
                break
        else:
            i += 1
    return segments[0] + "".join(("-" if restored else separator) + segment
                                 for restored, separator, segment
                                 in zip(restore, separators, segments[1:]))


def restore_identifiers(answer: str, context: str) -> str:
    """`answer` with every typographic dash inside an identifier the `context` spells with ASCII
    hyphens put back to `-`. Unchanged when the answer holds no typographic dash at all."""
    if not any(c in TYPOGRAPHIC_DASHES for c in answer):
        return answer
    return _RUN.sub(lambda m: _restore_run(m.group(0), context), answer)
