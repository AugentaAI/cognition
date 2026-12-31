"""External model consent for the optional post-digest prose layer.

Without consent, summaries stay extractive and the fold still succeeds.

Opts out of `conftest`'s blanket acknowledgement (filename contains "consent") and drives the
flag per test.
"""
from __future__ import annotations

import pytest

from cognition.ng_engine.llm import OVERRIDE_ENV, build_llm

PLATFORM = "AUGENTA_ALLOW_EXTERNAL_MODEL"


@pytest.fixture(autouse=True)
def _key_present(monkeypatch):
    """A credential IS configured throughout this file. That is the whole point: the failure this
    control exists for is a key seeded for one purpose silently enabling egress for another, so
    every test here must have the key and differ only in the acknowledgement."""
    monkeypatch.setenv("NEUROGENESIS_LLM_API_KEY", "sk-test")


def test_a_key_alone_no_longer_enables_the_layer(capsys):
    """THE regression guard. Before the control, presence of a credential WAS consent."""
    assert build_llm() is None
    err = capsys.readouterr().err
    assert PLATFORM in err
    assert "extractive" in err, "the operator must be told what they lost, not just that it's off"


def test_the_platform_acknowledgement_enables_it(monkeypatch):
    monkeypatch.setenv(PLATFORM, "on")
    assert build_llm() is not None


def test_the_per_caller_override_enables_it_alone(monkeypatch):
    """Allow engram prose while withholding claim synthesis: the two send different things —
    prose sends consolidated node text post-digest, synthesis sends raw turn spans pre-digest."""
    monkeypatch.setenv(OVERRIDE_ENV, "on")
    assert build_llm() is not None


def test_the_narrow_grant_survives_the_wire_not_just_the_resolve(monkeypatch):
    """`build_llm() is not None` is only half the claim. The egress backstop in `post_json` runs
    its own consent check, so a narrow grant that resolves and then raises at the first call
    would look like a provider outage from inside a fold — and this layer's whole posture is to
    degrade quietly rather than surface a policy decision as a transport error."""
    import json
    import urllib.request

    monkeypatch.setenv(OVERRIDE_ENV, "on")

    class _Resp:
        def read(self):
            return json.dumps({"choices": [{"message": {"content": "prose"}}]}).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **k: _Resp())
    generate = build_llm()
    assert generate is not None
    assert generate("summarize this engram") == "prose"


def test_the_override_can_withhold_this_layer_from_a_platform_grant(monkeypatch):
    monkeypatch.setenv(PLATFORM, "on")
    monkeypatch.setenv(OVERRIDE_ENV, "off")
    assert build_llm() is None


def test_it_degrades_rather_than_raising():
    """Explicitly pinned, because the alternative posture is defensible and wrong here: raising
    would turn an unacknowledged deployment into a crashed fold, when NG state is identical
    either way and only the prose changes."""
    try:
        assert build_llm() is None
    except Exception as e:                                  # pragma: no cover - the failure case
        pytest.fail(f"build_llm must degrade, not raise: {type(e).__name__}: {e}")


def test_a_missing_key_is_reported_before_the_boundary(monkeypatch, capsys):
    """Ordering: "no key" is the common benign state and must not be buried under a boundary
    warning about egress that was never going to happen."""
    monkeypatch.delenv("NEUROGENESIS_LLM_API_KEY", raising=False)
    monkeypatch.setenv("NEUROGENESIS_LLM_ENDPOINT", "https://openrouter.ai/api/v1")
    assert build_llm() is None
    err = capsys.readouterr().err
    assert "NEUROGENESIS_LLM_API_KEY" in err
    assert PLATFORM not in err
