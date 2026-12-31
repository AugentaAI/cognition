"""Paragraphs and chunks: the deterministic half of the document path.

Everything here runs before any model call, which is what makes a document's id space
replayable. The invariants are therefore about DETERMINISM and COVERAGE, not about quality.
"""
import random
import re

import pytest

from cognition.ng_wpc_p.document.segment import (DEFAULT_CHUNK_CHARS, normalize_text,
                                                 pack_chunks, segment_text, split_oversized,
                                                 split_paragraphs)

TS = "2026-09-20T10:00:00Z"


def _pack(text, **kw):
    return pack_chunks(split_paragraphs(text), ts=TS, **kw)


class TestNormalize:
    def test_line_endings_and_trailing_space(self):
        assert normalize_text("a  \r\nb\r\n") == "a\nb"

    def test_runs_of_blank_lines_collapse_to_one(self):
        assert normalize_text("a\n\n\n\n\nb") == "a\n\nb"

    def test_content_is_never_rewritten(self):
        """The prompt tells the model to copy names, paths and values exactly, and the grounding
        gate attests a claim against this text -- so a transform here would make both lie."""
        original = "Run `uv run --locked`, per PR #42 (Ré’sumé)."
        assert normalize_text(original) == original


class TestParagraphs:
    def test_blank_lines_separate_and_seqs_are_contiguous_from_one(self):
        paragraphs = split_paragraphs("first para\n\nsecond para\n\nthird")
        assert [p.seq for p in paragraphs] == [1, 2, 3]
        assert paragraphs[1].text == "second para"

    def test_a_paragraph_keeps_its_internal_line_breaks(self):
        assert split_paragraphs("line one\nline two\n\nnext")[0].text == "line one\nline two"

    def test_contentless_blocks_are_dropped_without_spending_a_seq(self):
        """A rule of dashes carries nothing to claim, and a gap in the numbering would invite a
        cite to a paragraph that was never rendered."""
        paragraphs = split_paragraphs("real text here\n\n---\n\n***\n\nmore real text")
        assert [(p.seq, p.text) for p in paragraphs] == [(1, "real text here"), (2, "more real text")]

    def test_pages_attribute_paragraphs_and_never_span_a_break(self):
        paragraphs = split_paragraphs("", pages=["page one para\n\nsecond", "page two para"])
        assert [(p.seq, p.page) for p in paragraphs] == [(1, 1), (2, 1), (3, 2)]

    def test_no_pages_means_no_page_attribution(self):
        assert all(p.page is None for p in split_paragraphs("a\n\nb"))

    def test_an_empty_document_has_no_paragraphs(self):
        assert split_paragraphs("   \n\n  ") == []


class TestChunks:
    def test_a_small_document_is_one_chunk(self):
        units = _pack("a short paragraph\n\nand another")
        assert len(units) == 1 and units[0].kind == "document"
        assert units[0].seqs == [1, 2]

    def test_every_paragraph_lands_in_exactly_one_chunk_in_order(self):
        paragraphs = split_paragraphs("\n\n".join(f"paragraph number {i}" for i in range(50)))
        units = pack_chunks(paragraphs, chunk_chars=100, ts=TS)
        seqs = [s for unit in units for s in unit.seqs]
        assert seqs == sorted(seqs) == [p.seq for p in paragraphs]

    def test_chunks_respect_the_budget(self):
        units = pack_chunks(split_paragraphs("\n\n".join(["x" * 90] * 10)), chunk_chars=200, ts=TS)
        assert len(units) > 1
        assert all(len(unit.joined_text()) <= 200 for unit in units)

    def test_a_paragraph_over_the_budget_is_a_caller_bug_not_a_silent_cut(self):
        """d1 cut it to its head and tail and said nothing. Paragraphs are sized by
        `split_paragraphs(max_chars=...)`; a mismatched budget must fail loudly instead."""
        with pytest.raises(ValueError, match="over the 500-char chunk budget"):
            pack_chunks(split_paragraphs("y" * 5000), chunk_chars=500, ts=TS)

    def test_segment_text_keeps_paragraphs_and_chunks_in_step(self):
        paragraphs, units = segment_text("y" * 5000, chunk_chars=500, ts=TS)
        assert [len(p.text) for p in paragraphs] == [500] * 10
        assert [s for u in units for s in u.seqs] == [p.seq for p in paragraphs]

    def test_a_document_that_fits_one_call_is_never_split(self):
        """Splitting a short document only lengthens its answer, so with the threshold on
        it stays one chunk; a longer one is chunked at `chunk_chars` exactly as before."""
        short = "\n\n".join(["a" * 380] * 4 + ["b" * 1500])  # 3,028 chars, the control's shape
        assert len(segment_text(short, chunk_chars=3000, ts=TS)[1]) == 2
        assert len(segment_text(short, chunk_chars=3000, ts=TS, single_call_chars=6000)[1]) == 1
        # Decided on the packed text: CRLFs and trailing spaces that normalization strips do not
        # push a document that fits one call into two.
        padded = "\r\n".join(["word " * 20 + "   "] * 60)  # 6,298 raw, 5,999 normalized
        assert len(segment_text(padded, chunk_chars=3000, ts=TS, single_call_chars=6000)[1]) == 1
        longer = "\n\n".join(["c" * 1400] * 6)  # 8,410 characters: past the threshold
        assert ([u.seqs for u in segment_text(longer, chunk_chars=3000, ts=TS, single_call_chars=6000)[1]]
                == [u.seqs for u in segment_text(longer, chunk_chars=3000, ts=TS)[1]])

    def test_packing_is_deterministic(self):
        text = "\n\n".join(f"paragraph {i} with some words in it" for i in range(30))
        first = [u.seqs for u in pack_chunks(split_paragraphs(text), chunk_chars=300, ts=TS)]
        second = [u.seqs for u in pack_chunks(split_paragraphs(text), chunk_chars=300, ts=TS)]
        assert first == second

    def test_events_carry_what_the_rest_of_the_pipeline_reads(self):
        unit = _pack("a paragraph", modality="config", document="x.toml")[0]
        event = unit.events[0]
        assert event["seq"] == 1 and event["kind"] == "paragraph"
        assert event["ts"] == TS and event["modality"] == "config" and event["document"] == "x.toml"

    def test_a_nonpositive_budget_is_a_caller_bug(self):
        with pytest.raises(ValueError):
            pack_chunks(split_paragraphs("a"), chunk_chars=0, ts=TS)


def _letters(text):
    """Every letter and digit, in order, in any script -- what a split may never lose."""
    return re.sub(r"[\W_]", "", text)


def _d1_paragraphs(text):
    """d1's rule, restated: blank-line blocks with an ASCII letter or digit, numbered 1..N."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", normalize_text(text))]
    kept = [b for b in blocks if b and re.search(r"[A-Za-z0-9]", b)]
    return [(i + 1, b) for i, b in enumerate(kept)]


def _document(rng):
    """A seeded document mixing what d1 lost: blank-line-free CSV runs, unspaced lines, spaced
    long lines, non-Latin prose, rules, tabs and ordinary paragraphs."""
    words = ["alpha", "beta", "gamma", "delta", "tool", "run", "csv", "id", "Ω", "日本語", "μέτρο"]
    blocks = []
    for _ in range(rng.randint(1, 12)):
        kind = rng.choice(["para", "csv", "unspaced", "spaced", "unicode", "rule", "tabs"])
        if kind == "para":
            blocks.append(" ".join(rng.choice(words) for _ in range(rng.randint(1, 40))))
        elif kind == "csv":
            blocks.append("\n".join(",".join(str(rng.randint(0, 999)) for _ in range(rng.randint(1, 9)))
                                    for _ in range(rng.randint(1, 900))))
        elif kind == "unspaced":
            blocks.append("x" * rng.randint(1, 14000) + str(rng.randint(0, 9)))
        elif kind == "spaced":
            blocks.append(" ".join("w%d" % rng.randint(0, 99) for _ in range(rng.randint(1, 3000))))
        elif kind == "unicode":
            blocks.append("日本語の文章です。" * rng.randint(1, 1500))
        elif kind == "rule":
            blocks.append("-" * rng.randint(1, 80))
        else:
            blocks.append("\t".join(rng.choice(words) for _ in range(rng.randint(1, 200))))
    return "\n\n".join(blocks)


class TestNothingIsLost:
    """d2's contract: whatever a document holds, every letter and digit reaches a
    paragraph, every paragraph fits the budget, and nothing is ever elided."""

    @pytest.mark.parametrize("chunk_chars", [37, 120, 500, DEFAULT_CHUNK_CHARS])
    def test_seeded_documents(self, chunk_chars):
        for seed in range(150):
            rng = random.Random(seed * 1000 + chunk_chars)
            text = _document(rng)
            paragraphs, units = segment_text(text, chunk_chars=chunk_chars, ts=TS)
            assert all(len(p.text) <= chunk_chars for p in paragraphs), seed
            assert _letters("".join(p.text for p in paragraphs)) == _letters(normalize_text(text)), seed
            assert [p.seq for p in paragraphs] == list(range(1, len(paragraphs) + 1)), seed
            assert not any("omitted" in p.text for p in paragraphs), seed
            assert [s for u in units for s in u.seqs] == [p.seq for p in paragraphs], seed
            assert all(len(u.joined_text()) <= chunk_chars for u in units), seed

    def test_an_ordinary_document_segments_exactly_as_d1_did(self):
        """No block over the budget means no split, so every chunk -- and every chunk artifact
        keyed on its rendered text -- is byte-identical across the version bump."""
        for seed in range(100):
            rng = random.Random(seed)
            text = "\n\n".join(" ".join("w%d" % rng.randint(0, 99) for _ in range(rng.randint(1, 60)))
                                for _ in range(rng.randint(1, 40)))
            assert [(p.seq, p.text) for p in split_paragraphs(text)] == _d1_paragraphs(text)

    def test_a_csv_with_no_blank_lines_is_covered_row_for_row(self):
        rows = [f"{i},name-{i},{i * 7 % 13},note for row {i}" for i in range(4000)]
        paragraphs = split_paragraphs("\n".join(rows))
        assert all(len(p.text) <= DEFAULT_CHUNK_CHARS for p in paragraphs)
        assert [row for p in paragraphs for row in p.text.split("\n")] == rows

    def test_an_unspaced_line_wraps_at_the_budget(self):
        assert [len(piece) for piece in split_oversized("a" * 13000, 6000)] == [6000, 6000, 1000]

    def test_a_spaced_line_wraps_between_words(self):
        line = " ".join(f"word{i:04d}" for i in range(2000))
        pieces = split_oversized(line, 500)
        assert all(len(piece) <= 500 for piece in pieces)
        assert " ".join(pieces).split(" ") == line.split(" ")

    def test_wrapped_prose_is_cut_at_a_sentence_end_not_a_mid_sentence_line_break(self):
        """d3: d2 packed whole lines, so a hard-wrapped paragraph was cut wherever a
        line happened to end, usually mid-sentence."""
        block = "The deploy runbook names the rollback owner\nand the paging channel for it. " * 200
        pieces = split_oversized(block.strip(), 3000)
        assert len(pieces) > 1 and all(piece.endswith("for it.") for piece in pieces)
        assert " ".join(pieces).split() == block.split()

    def test_a_csv_with_sentences_in_quoted_cells_is_still_cut_between_rows(self):
        """A sentence end in a quoted cell must not outrank the row boundary."""
        for first in ("{i}", "user{i}", "alice{i}@example.com"):
            rows = [first.format(i=i) + ',"Shipped. Follow up next week",ok' for i in range(400)]
            pieces = split_oversized("\n".join(rows), 3000)
            assert len(pieces) > 1
            assert [row for piece in pieces for row in piece.split("\n")] == rows, first

    def test_a_split_page_keeps_its_page(self):
        paragraphs = split_paragraphs("", pages=["short", "\n".join(["row,1,2,3"] * 2000)],
                                      max_chars=500)
        assert paragraphs[0].page == 1
        assert len(paragraphs) > 2 and all(p.page == 2 for p in paragraphs[1:])

    def test_a_paragraph_in_any_script_is_kept(self):
        """d1 kept a block only if it held an ASCII letter or digit, so a page of Japanese or
        Greek produced no paragraphs at all."""
        assert [p.text for p in split_paragraphs("日本語の文章です。\n\nμέτρο\n\n---")] == [
            "日本語の文章です。", "μέτρο"]
