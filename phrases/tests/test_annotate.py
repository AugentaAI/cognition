"""Invariants of the whole rule pass, checked on every row of a synthetic claim corpus, plus the
pinned digest of what the pass produces on it.

THE DIGEST IS A CHANGE DETECTOR, not a correctness claim (the per-extractor goldens are those).
Stored rows are only re-annotated when `RULE_VERSION` moves, so any change to what the rule pass
emits must bump it. When this test fails on purpose: bump `RULE_VERSION`, then re-pin.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from cognition.phrases import (RULE_VERSION, TYPES, Phrase, annotate_rule, owner, with_ordinals)
from cognition.phrases.types import MAX_VALUE_CHARS

CORPUS = [json.loads(line) for line in
          (Path(__file__).parent / "fixtures" / "claims.jsonl").read_text("utf-8").splitlines()
          if line.strip()]

PINNED_VERSION = "rule-v2"
PINNED_DIGEST = "ee56a2ddebbb8e0a"


def _rows():
    for item in CORPUS:
        yield item, annotate_rule(item["text"], item["timestamp"])


def test_every_span_slices_back_to_its_raw_text_in_code_points():
    for item, rows in _rows():
        for p in rows:
            assert item["text"][p.start:p.end] == p.value_raw, (item["text"], p)


def test_spans_of_different_phrases_never_overlap():
    for item, rows in _rows():
        spans = sorted({(p.start, p.end) for p in rows})
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            assert e1 <= s2, (item["text"], spans)


def test_the_rule_pass_only_emits_rule_types_from_the_rule_source():
    for _, rows in _rows():
        for p in rows:
            assert p.source == "rule" and owner(p.type) == "rule"


def test_output_is_deterministic_and_ordinals_are_dense_and_stable():
    for item in CORPUS:
        first = annotate_rule(item["text"], item["timestamp"])
        second = annotate_rule(item["text"], item["timestamp"])
        assert first == second
        ordinals = [o for o, _ in with_ordinals(first)]
        assert ordinals == list(range(len(first)))
        assert with_ordinals(first) == with_ordinals(list(reversed(first)))


def test_times_are_non_empty_intervals_and_quantities_carry_values():
    for _, rows in _rows():
        for p in rows:
            if p.type == "time":
                assert p.t_from < p.t_to and p.t_from.tzinfo is not None
            if p.type == "quantity":
                assert p.num_value is not None and p.unit


def test_non_ascii_text_keeps_offsets_in_code_points():
    text = "The order of 中文 tokens must not shift offsets: see src/中文/notes.md and DEMO-12."
    rows = annotate_rule(text)
    assert [p.value_norm for p in rows] == ["file:notes.md", "path:src/中文/notes.md",
                                            "ticket:demo-12"]
    assert all(text[p.start:p.end] == p.value_raw for p in rows)


def test_empty_text_yields_nothing():
    assert annotate_rule("") == []


def test_long_values_are_clipped_not_refused():
    """The only case where ``value_raw`` is shorter than its span: stored strings are capped."""
    rows = annotate_rule("See src/" + "a" * 600 + ".md now.")
    assert rows
    assert all(len(p.value_norm) <= MAX_VALUE_CHARS and len(p.value_raw) <= MAX_VALUE_CHARS
               for p in rows)


@pytest.mark.parametrize("kwargs, message", [
    (dict(type="mood"), "unknown phrase type"),
    (dict(source="human"), "unknown phrase source"),
    (dict(confidence=0.0), "confidence"),
    (dict(start=3, end=None), "both start and end"),
    (dict(start=5, end=5), "empty or inverted"),
    (dict(value_norm=""), "non-empty"),
])
def test_a_phrase_refuses_an_invalid_record(kwargs, message):
    base = dict(type="identifier", value_norm="gh:1", source="rule", confidence=0.9)
    with pytest.raises(ValueError, match=message):
        Phrase(**{**base, **kwargs})


def test_every_type_has_exactly_one_owner():
    assert {owner(t) for t in TYPES} == {"rule", "model"}
    with pytest.raises(ValueError):
        owner("mood")


def _digest() -> str:
    lines = []
    for item, rows in _rows():
        for o, p in with_ordinals(rows):
            lines.append(json.dumps([item["text"][:24], o, p.type, p.value_norm, p.start, p.end,
                                     p.num_value, p.unit,
                                     p.t_from.isoformat() if p.t_from else None,
                                     p.t_to.isoformat() if p.t_to else None],
                                    ensure_ascii=False))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def test_the_corpus_digest_is_pinned_to_the_rule_version():
    digest = _digest()
    assert (RULE_VERSION, digest) == (PINNED_VERSION, PINNED_DIGEST), (
        f"The rule pass now emits different rows (digest {digest}). Stored rows only re-annotate "
        "when RULE_VERSION moves: bump it in types.py, then re-pin PINNED_VERSION and "
        "PINNED_DIGEST here.")
