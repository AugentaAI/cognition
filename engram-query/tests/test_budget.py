"""Test token estimation and provider-specific budget ceilings."""
import pytest

from cognition.engram_query.budget import (CONTEXT_AUTO_DEFAULT_BUDGET, CONTEXT_DEFAULT_BUDGET,
                                           CONTEXT_MAX_BUDGET,
                                           CONTEXT_MIN_BUDGET, DEFAULT_ANSWER_FILL,
                                           OUTPUT_RESERVE, BudgetUnavailable,
                                           answer_input_budget, context_budget_tokens,
                                           estimate_tokens, provider_pin)

OPENROUTER = "https://openrouter.ai/api/v1"
NEMOTRON = "nvidia/nemotron-3.5-lightning"


def test_the_estimate_errs_high_against_prose():
    prose = "The deploy failed because the dependency lock was stale. " * 100
    assert estimate_tokens(prose) >= len(prose) / 4.0
    assert estimate_tokens("") == 0
    assert estimate_tokens("abc") == 2


def test_the_pin_is_read_off_the_request_policy():
    assert provider_pin(OPENROUTER, NEMOTRON) is None  # a closed failover pool, not a single pin
    assert provider_pin(OPENROUTER, "example/unknown") is None
    assert provider_pin("https://model.example/v1", NEMOTRON) is None


def test_the_pinned_model_fills_to_the_default_below_its_ceiling():
    assert answer_input_budget(OPENROUTER, NEMOTRON) == DEFAULT_ANSWER_FILL


def test_failover_uses_the_smallest_provider_window(monkeypatch):
    from cognition.engram_query import budget
    monkeypatch.setitem(budget.MODEL_WINDOWS, (NEMOTRON, "deepinfra"), 65_536)
    assert answer_input_budget(OPENROUTER, NEMOTRON, configured=999_999) == 65_536 - OUTPUT_RESERVE


def test_one_unknown_failover_limit_refuses_an_automatic_budget(monkeypatch):
    from cognition.engram_query import budget
    monkeypatch.delitem(budget.MODEL_WINDOWS, (NEMOTRON, "deepinfra"))
    with pytest.raises(BudgetUnavailable, match="no known context window"):
        answer_input_budget(OPENROUTER, NEMOTRON)
    assert answer_input_budget(OPENROUTER, NEMOTRON, required=False) is None


def test_an_operator_budget_replaces_the_default_but_never_passes_the_ceiling():
    assert answer_input_budget(OPENROUTER, NEMOTRON, configured="50000") == 50_000
    assert answer_input_budget(OPENROUTER, NEMOTRON, configured="999999") == 262_144 - OUTPUT_RESERVE


def test_an_unknown_model_is_refused_unless_an_operator_sets_its_budget():
    with pytest.raises(BudgetUnavailable, match="RECALL_ANSWER_INPUT_BUDGET"):
        answer_input_budget(OPENROUTER, "example/unknown")
    with pytest.raises(BudgetUnavailable, match="unpinned"):
        answer_input_budget("https://or.example/api/v1", NEMOTRON)
    assert answer_input_budget(OPENROUTER, "example/unknown", configured="12000") == 12_000


def test_an_unknown_model_reports_no_budget_rather_than_raising_when_it_is_not_required():
    assert answer_input_budget(OPENROUTER, "example/unknown", required=False) is None
    assert answer_input_budget(OPENROUTER, NEMOTRON, required=False) == DEFAULT_ANSWER_FILL
    with pytest.raises(BudgetUnavailable, match="positive integer"):
        answer_input_budget(OPENROUTER, "example/unknown", configured="lots", required=False)


@pytest.mark.parametrize("raw", ["abc", "0", "-5", "1.5"])
def test_a_nonsense_operator_budget_is_refused(raw):
    with pytest.raises(BudgetUnavailable, match="positive integer"):
        answer_input_budget(OPENROUTER, NEMOTRON, configured=raw)


def test_context_budgets_default_by_origin_and_clamp():
    assert context_budget_tokens(None) == CONTEXT_DEFAULT_BUDGET == 6_000
    assert context_budget_tokens(None, origin="manual") == 6_000
    assert context_budget_tokens(None, origin="auto") == CONTEXT_AUTO_DEFAULT_BUDGET == 1_500
    assert context_budget_tokens(1, origin="auto") == CONTEXT_MIN_BUDGET
    assert context_budget_tokens(10**9) == CONTEXT_MAX_BUDGET
    assert context_budget_tokens(2500, origin="auto") == 2500
