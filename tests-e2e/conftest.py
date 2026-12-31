"""Clear model credentials for the offline integration tests."""
from __future__ import annotations

import pytest

#: Every env var that can turn a live LLM call on, in any of the three callers.
LLM_ENV = (
    "NEUROGENESIS_LLM_API_KEY", "NEUROGENESIS_LLM_ENDPOINT", "NEUROGENESIS_LLM_MODEL",
    "NEUROGENESIS_LLM_REASONING_EFFORT", "NEUROGENESIS_LLM_TIMEOUT",
    "NEUROGENESIS_LLM_MAX_TOKENS", "NEUROGENESIS_LLM_GATE", "NEUROGENESIS_LLM_PROSE",
    "NEUROGENESIS_LLM_AZURE_ENDPOINT", "NEUROGENESIS_LLM_AZURE_API_KEY",
    "WPC_P_LLM_API_KEY", "WPC_P_LLM_ENDPOINT", "WPC_P_LLM_MODEL",
    "WPC_P_LLM_REASONING_EFFORT", "WPC_P_LLM_JSON_MODE", "WPC_P_LLM_JSON_SCHEMA",
    "EIQP_LLM_API_KEY", "EIQP_LLM_ENDPOINT", "EIQP_LLM_MODEL", "EIQP_LLM_REASONING_EFFORT",
    "OPENROUTER_API_KEY",
)

@pytest.fixture(autouse=True)
def _sealed_env(monkeypatch, request):
    """Avoid using developer credentials during offline tests."""
    if request.node.get_closest_marker("live"):
        return
    for var in LLM_ENV:
        monkeypatch.delenv(var, raising=False)


def pytest_configure(config):
    config.addinivalue_line("markers", "live: makes real, metered OpenRouter calls")
