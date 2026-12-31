"""Quantities with a unit, converted to one canonical unit per dimension.

| dimension | canonical unit | examples |
|---|---|---|
| duration | seconds (``s``) | ``250 ms``, ``28.6 s``, ``15 minutes`` |
| bytes | bytes (``B``) | ``512 MiB``, ``16Gi``, ``2 GB`` (never a bare ``B``) |
| tokens | tokens | ``1.5k tokens``, ``32k tokens`` |
| percent / pp | the number as written | ``92%``, ``+4.7 pp`` |
| usd / eur | the currency unit | ``$2.00``, ``$0.0003``, ``40 EUR`` |
| ratio | the factor (``x``) | ``3x``, ``10×`` ("3 times" is a count of times) |
| count | how many, with the counted noun singularized in ``unit`` | ``1,638 rows``, ``51 passed`` |

A bare number is not a quantity: without a unit it cannot be compared with anything a question
asks. A range (``60-90%``) stores its LOWER bound in ``num_value``; the raw text keeps both.
Counts are also read spelled out (``two repos``), hyphenated as a modifier (``30-second``,
``861-node``) and as a sample size (``n=12`` -> ``qty:count:sample``).
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from .. import normalize
from ..types import Phrase

_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_SCALE = {"k": 1e3, "K": 1e3, "m": 1e6, "M": 1e6, "b": 1e9, "B": 1e9, "bn": 1e9}

_DURATION = {"ns": 1e-9, "µs": 1e-6, "us": 1e-6, "ms": 1e-3, "s": 1.0, "sec": 1.0, "secs": 1.0,
             "second": 1.0, "seconds": 1.0, "min": 60.0, "mins": 60.0, "minute": 60.0,
             "minutes": 60.0, "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0,
             "hours": 3600.0, "day": 86400.0, "days": 86400.0, "week": 604800.0,
             "weeks": 604800.0}
#: No bare "B": "480B" and "9B" are model parameter counts far more often than byte sizes.
_BYTES = {"KB": 1e3, "kB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12, "KiB": 2**10,
          "MiB": 2**20, "GiB": 2**30, "TiB": 2**40, "Ki": 2**10, "Mi": 2**20, "Gi": 2**30,
          "Ti": 2**40}

_UNIT_RE = "|".join(sorted({re.escape(u) for u in list(_DURATION) + list(_BYTES)}, key=len,
                           reverse=True))
#: Number, optional scale suffix, optional range, then a unit.
_WITH_UNIT = re.compile(
    rf"(?<![\w.#$€-])([+-]?{_NUM})(k|K|M|bn)?(?:\s*(?:-|–|to)\s*({_NUM})(k|K|M|bn)?)?\s?"
    rf"(%|percent\b|pp\b|percentage points?\b|tokens?\b|USD\b|dollars?\b|EUR\b|euros?\b|x\b|×|"
    rf"(?:{_UNIT_RE})(?![\w/]))")
_MONEY = re.compile(rf"(?<![\w$])([$€])\s?({_NUM})(k|K|M|B|bn)?(?![\w.])")
#: "1,638 new rows", "304 insertions", "51 passed": a number, then a plural noun, or one modifier
#: word and a plural noun. "=1 and trusts" and "2 algebra holds" are not counts.
_COUNT = re.compile(rf"(?<![\w.#$€/=:-])({_NUM})(k|K|M)?\s+([a-z][a-z-]*)(?:\s+([a-z][a-z]+))?\b")
#: Counts spelled out ("two repos", "three planned changes"). From two: "one" is an article far
#: more often than a count.
_WORD_NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                 "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20}
_WORD_COUNT = re.compile(rf"\b((?i:{'|'.join(_WORD_NUMBERS)}))\s+([a-z][a-z-]*)"
                         r"(?:\s+([a-z][a-z]+))?\b")
#: A number joined to a singular unit or noun as a modifier: "30-second", "8,192-token",
#: "861-node", "24-feature".
_HYPHENATED = re.compile(rf"(?<![\w.#$€/=:-])({_NUM})(k|K|M)?-([a-z]+)\b(?!-)")
#: A sample size: "n=12", "n = 1,540".
_SAMPLE_SIZE = re.compile(r"(?<![\w.])n\s*=\s*(\d{1,3}(?:,\d{3})+|\d+)\b")
#: A number right after a PR or issue keyword is the reference, not a count ("PR 27 sets").
_AFTER_REFERENCE = re.compile(r"(?:\bPRs?|[Pp]ull [Rr]equests?|[Ii]ssues?)\s*#?$")
#: "173 input tokens", "4k output tokens": a token count with its kind in between.
_TOKEN_KINDS = frozenset({"input", "output", "prompt", "completion", "context", "reasoning",
                          "cached", "billed", "claim", "member"})
_TEST_OUTCOMES = frozenset({"passed", "failed", "skipped", "errored", "flaked"})
_NOT_NOUNS = frozenset({"was", "is", "has", "does", "its", "this", "as", "us", "yes", "less",
                        "plus", "across", "various", "previous", "always", "perhaps", "thus",
                        "process", "access", "class", "status", "basis", "analysis", "focus",
                        "bonus", "bus", "gas", "minus", "versus", "consensus", "corpus",
                        "percent", "tokens", "seconds", "minutes", "hours", "days",
                        "weeks", "months", "years", "ms", "dollars", "euros", "points"})
_MODIFIERS = frozenset({"new", "old", "more", "fewer", "other", "extra", "total", "unique",
                        "distinct", "separate", "custom", "open", "active", "live", "large",
                        "small", "big", "major", "minor", "real", "raw", "main", "top", "key",
                        "core", "full", "empty", "same", "different", "independent", "remaining",
                        "consecutive", "concurrent", "parallel", "local", "remote", "public",
                        "private", "known", "unknown", "valid", "invalid", "stale", "fresh"})
_ADJECTIVE_ENDINGS = ("ed", "ing", "al", "ive", "ous", "ful", "able", "ible", "ic", "less",
                      "ary", "ent", "ant", "ish")


def _value(number: str, scale: Optional[str]) -> float:
    return float(number.replace(",", "")) * (_SCALE.get(scale, 1.0) if scale else 1.0)


def _singular(noun: str) -> str:
    if noun.endswith("ies") and len(noun) > 4:
        return noun[:-3] + "y"
    for suffix in ("sses", "xes", "ches", "shes", "zes"):
        if noun.endswith(suffix):
            return noun[:-2]
    return noun[:-1] if noun.endswith("s") and not noun.endswith("ss") else noun


def _classify(unit: str) -> Tuple[str, float, str]:
    """(dimension, multiplier to the canonical unit, canonical unit) for a matched unit."""
    lowered = unit.lower()
    if unit in ("%", "percent"):
        return "percent", 1.0, "%"
    if lowered.startswith("pp") or lowered.startswith("percentage point"):
        return "pp", 1.0, "pp"
    if lowered.startswith("token"):
        return "tokens", 1.0, "token"
    if unit == "USD" or lowered.startswith("dollar"):
        return "usd", 1.0, "USD"
    if unit == "EUR" or lowered.startswith("euro"):
        return "eur", 1.0, "EUR"
    if unit in ("x", "×"):
        return "ratio", 1.0, "x"
    if unit in _BYTES:
        return "bytes", float(_BYTES[unit]), "B"
    return "duration", _DURATION[unit], "s"


def _phrase(text: str, start: int, end: int, dimension: str, value: float, unit: str,
            confidence: float = 0.9, noun: Optional[str] = None) -> Phrase:
    return Phrase(type="quantity", value_norm=normalize.quantity(dimension, noun), source="rule",
                  confidence=confidence, start=start, end=end, value_raw=text[start:end],
                  num_value=value, unit=unit, priority=5)


def extract(text: str) -> List[Phrase]:
    found: List[Phrase] = []
    for m in _WITH_UNIT.finditer(text):
        number, scale, _upper, _upper_scale, unit = m.groups()
        dimension, multiplier, canonical = _classify(unit)
        found.append(_phrase(text, m.start(), m.end(), dimension,
                             _value(number, scale) * multiplier, canonical))
    for m in _MONEY.finditer(text):
        currency, number, scale = m.groups()
        dimension = "usd" if currency == "$" else "eur"
        found.append(_phrase(text, m.start(), m.end(), dimension, _value(number, scale),
                             dimension.upper()))
    for m in _COUNT.finditer(text):
        number, scale, first, second = m.groups()
        if _AFTER_REFERENCE.search(text[max(0, m.start() - 20):m.start()]):
            continue
        if second in ("token", "tokens") and first in _TOKEN_KINDS:
            found.append(_phrase(text, m.start(), m.end(4), "tokens", _value(number, scale),
                                 "token"))
            continue
        counted = _counted(m, first, second, offset=1)
        if counted:
            noun, end = counted
            found.append(_phrase(text, m.start(), end, "count", _value(number, scale), noun, 0.8,
                                 noun))
    for m in _WORD_COUNT.finditer(text):
        counted = _counted(m, m.group(2), m.group(3))
        if counted:
            noun, end = counted
            found.append(_phrase(text, m.start(), end, "count",
                                 float(_WORD_NUMBERS[m.group(1).lower()]), noun, 0.75, noun))
    for m in _HYPHENATED.finditer(text):
        number, scale, word = m.groups()
        value = _value(number, scale)
        if word in _DURATION:
            found.append(_phrase(text, m.start(), m.end(), "duration", value * _DURATION[word], "s"))
        elif word == "token":
            found.append(_phrase(text, m.start(), m.end(), "tokens", value, "token"))
        elif len(word) >= 3 and word not in _NOT_HYPHEN_NOUNS:
            found.append(_phrase(text, m.start(), m.end(), "count", value, word, 0.75, word))
    for m in _SAMPLE_SIZE.finditer(text):
        found.append(_phrase(text, m.start(), m.end(), "count", _value(m.group(1), None), "sample",
                             0.8, "sample"))
    return found


#: Words after "<number>-" that are not counted nouns: ordinals, ranges and suffixes.
_NOT_HYPHEN_NOUNS = frozenset({"th", "st", "nd", "rd", "ish", "odd", "plus", "way", "fold",
                               "year", "month", "time", "times", "bit", "core"})


def _counted(m: re.Match, first: str, second: Optional[str], offset: int = 0):
    """``(singular noun, end)`` when the words after a number make it a count, else ``None``.
    ``first`` and ``second`` are match groups ``2 + offset`` and ``3 + offset``."""
    word_group, next_group = 2 + offset, 3 + offset
    if first in _TEST_OUTCOMES:
        return first, m.end(word_group)
    if _plural_noun(first):
        return _singular(first), m.end(word_group)
    if second and _modifier(first) and _plural_noun(second):
        return _singular(second), m.end(next_group)
    return None


def _plural_noun(word: str) -> bool:
    return (len(word) >= 3 and word.endswith("s") and not word.endswith(("ss", "us", "is"))
            and word not in _NOT_NOUNS)


def _modifier(word: str) -> bool:
    return word in _MODIFIERS or "-" in word or (len(word) > 4 and word.endswith(_ADJECTIVE_ENDINGS))
