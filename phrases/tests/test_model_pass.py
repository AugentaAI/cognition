"""The model pass without a model: cue candidates, the question map, and turning answers into rows.

`_answers` builds a well-formed answer set for any question map, the shape
`SystemOneClient.decide` returns after validation, so each case states only what it changes.
"""
from __future__ import annotations

import pytest

from cognition.llm_transport import validate_questions
from cognition.phrases import (MODEL_TYPES, QUESTIONS_VERSION, Thresholds, annotate_rule,
                               candidates, model_request, rows_from_decision)
from cognition.phrases.cues import MAX_CANDIDATES
from cognition.phrases.questions import ALWAYS_PRESENT, NONE_OPTION, SUBLABELS, build

CLAIM = ("The agent will probably drop the fruit order because the delivery failed, and "
         "it must never run on 2026-10-03 again.")


def _answers(questions, noul=None, kinds=None, cands=None):
    """Answers for every question: ``noul`` maps type -> p(yes) (default 0.1), ``kinds`` maps
    type -> (choice, p) (default an unsure 0.4, so certainty abstains unless a case sets it),
    ``cands`` maps index -> (choice, p)."""
    noul, kinds, cands = noul or {}, kinds or {}, cands or {}
    out = {}
    for name, q in questions.items():
        if q["type"] == "noul":
            out[name] = {"type": "noul", "noul": noul.get(name[4:], 0.1)}
            continue
        options = list(q["criteria"])
        if name.startswith("kind_"):
            choice, p = kinds.get(name[5:], (options[0], 0.4))
        else:
            choice, p = cands.get(int(name[5:]), (NONE_OPTION, 0.9))
        rest = (1.0 - p) / (len(options) - 1)
        out[name] = {"type": "choice", "choice": choice, "confidence": p,
                     "probabilities": {o: (p if o == choice else rest) for o in options}}
    return out


# ------------------------------------------------------------------ cue candidates

def test_cues_propose_typed_spans_in_text_order():
    found = [(c.raw, c.hints) for c in candidates(CLAIM, annotate_rule(CLAIM))]
    assert ("will", ("intent",)) in found
    assert ("probably", ("certainty",)) in found
    assert ("because", ("causal",)) in found
    assert ("failed", ("state",)) in found
    assert ("must", ("constraint",)) in found
    starts = [CLAIM.index(raw) for raw, _ in found]
    assert starts == sorted(starts)


def test_a_cue_inside_a_rule_phrase_is_skipped():
    text = "Nothing landed since 2026-09-28."
    assert [c.raw for c in candidates(text, annotate_rule(text, "2026-10-09T00:00:00Z"))] == []
    assert [c.raw for c in candidates("It failed since the lock was stale.")] == [
        "failed", "since", "was stale"]


def test_one_span_can_hint_two_types():
    (need,) = [c for c in candidates("We need to rotate the key.") if c.raw == "need to"]
    assert need.hints == ("intent", "constraint")


def test_candidates_are_capped():
    text = " ".join(["it ran, created, updated, added, removed, deleted, fixed, merged, deployed, "
                     "migrated and reverted"])
    assert len(candidates(text)) == MAX_CANDIDATES


# ------------------------------------------------------------------ the question map

def test_the_question_map_is_valid_system_one_and_deterministic():
    state, questions, cands = model_request(CLAIM, annotate_rule(CLAIM))
    validate_questions(questions)
    assert state == CLAIM
    assert set(questions) == ({f"has_{t}" for t in MODEL_TYPES if t not in ALWAYS_PRESENT}
                              | {f"kind_{t}" for t in MODEL_TYPES}
                              | {f"cand_{i}" for i in range(len(cands))})
    assert "has_certainty" not in questions and "kind_certainty" in questions
    assert model_request(CLAIM, annotate_rule(CLAIM))[1] == questions
    assert QUESTIONS_VERSION == "model-v1"


def test_option_order_is_shuffled_per_claim_but_options_are_unchanged():
    a = build("one claim about a failure", [])
    b = build("another claim entirely, about a release", [])
    assert set(a["kind_certainty"]["criteria"]) == set(SUBLABELS["certainty"])
    orders = {tuple(q["kind_certainty"]["criteria"]) for q in (a, b)}
    assert len(orders) == 2 or tuple(a["kind_state"]["criteria"]) != tuple(b["kind_state"]["criteria"])


def test_an_excerpt_rides_in_the_state_after_the_claim():
    state, _, _ = model_request(CLAIM, excerpt="tool_result: exit 1")
    assert state.startswith("CLAIM: " + CLAIM) and state.endswith("tool_result: exit 1")


# ------------------------------------------------------------------ answers -> rows

def test_a_present_type_gets_one_row_per_confirmed_span():
    _, questions, cands = model_request(CLAIM, annotate_rule(CLAIM))
    because = next(i for i, c in enumerate(cands) if c.raw == "because")
    decision = rows_from_decision(CLAIM, cands, _answers(
        questions, noul={"causal": 0.95}, kinds={"causal": ("cause", 0.9)},
        cands={because: ("causal", 0.8)}))
    (row,) = decision.phrases
    assert (row.type, row.value_norm, row.value_raw, row.source) == (
        "causal", "causal:cause", "because", "model")
    assert CLAIM[row.start:row.end] == "because"
    assert decision.present_types == ("causal",) and decision.unknown_types == ("certainty",)


def test_a_present_type_with_no_confirmed_span_gets_a_claim_level_row():
    _, questions, cands = model_request(CLAIM, annotate_rule(CLAIM))
    decision = rows_from_decision(CLAIM, cands, _answers(
        questions, noul={"intent": 0.9}, kinds={"intent": ("plan", 0.7)}))
    (row,) = decision.phrases
    assert (row.value_norm, row.start, row.end, row.confidence) == ("intent:plan", None, None, 0.9)


def test_the_abstain_band_records_unknown_types_and_writes_no_rows_for_them():
    _, questions, cands = model_request(CLAIM, annotate_rule(CLAIM))
    decision = rows_from_decision(CLAIM, cands, _answers(questions, noul={"state": 0.36}))
    assert decision.phrases == ()
    # state sits inside the band; certainty's kind answer (0.4) is below the sub-label floor
    assert decision.unknown_types == ("state", "certainty")


def test_certainty_is_present_whenever_its_kind_is_sure_and_is_never_a_mismatch():
    _, questions, cands = model_request(CLAIM, annotate_rule(CLAIM))
    probably = next(i for i, c in enumerate(cands) if c.raw == "probably")
    sure = rows_from_decision(CLAIM, cands, _answers(
        questions, kinds={"certainty": ("hedged", 0.8)}, cands={probably: ("certainty", 0.7)}))
    (row,) = sure.phrases
    assert (row.value_norm, row.value_raw) == ("certainty:hedged", "probably")
    assert sure.present_types == ("certainty",) and sure.unknown_types == ()
    claim_level = rows_from_decision(CLAIM, cands, _answers(
        questions, kinds={"certainty": ("asserted", 0.6)}))
    assert [(p.value_norm, p.start, p.confidence) for p in claim_level.phrases] == [
        ("certainty:asserted", None, 0.6)]


def test_an_unsure_sublabel_is_spelled_unspecified():
    _, questions, cands = model_request(CLAIM, annotate_rule(CLAIM))
    decision = rows_from_decision(CLAIM, cands, _answers(
        questions, noul={"state": 0.99}, kinds={"state": ("failed", 0.3)}))
    assert [p.value_norm for p in decision.phrases] == ["state:unspecified"]


def test_a_span_picked_for_an_absent_type_is_ignored():
    _, questions, cands = model_request(CLAIM, annotate_rule(CLAIM))
    decision = rows_from_decision(CLAIM, cands, _answers(questions, cands={0: ("action", 0.99)}))
    assert decision.phrases == ()


def test_thresholds_must_leave_a_band():
    with pytest.raises(ValueError):
        Thresholds(present=0.4, absent=0.6)
