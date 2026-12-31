"""External answer generation requires explicit consent."""
from __future__ import annotations

import pytest

from cognition.engram_query.llm_answerer import OVERRIDE_ENV, resolve_answerer
from cognition.llm_transport import ConsentError

PLATFORM = "AUGENTA_ALLOW_EXTERNAL_MODEL"


@pytest.fixture(autouse=True)
def _key_present(monkeypatch):
    """A credential IS configured throughout. The failure being guarded against is a key seeded
    for one purpose silently enabling egress for another."""
    monkeypatch.setenv("EIQP_LLM_API_KEY", "sk-test")


def test_a_key_alone_no_longer_resolves_an_answerer():
    with pytest.raises(ConsentError):
        resolve_answerer()


def test_the_error_names_what_would_cross():
    """An operator being asked to approve egress needs to know what crosses — for this caller
    that is retrieved MEMORY plus a live question, not just 'some text'."""
    with pytest.raises(ConsentError) as excinfo:
        resolve_answerer()
    message = str(excinfo.value)
    assert "engram-query answerer" in message
    assert "exp-nodes" in message and "query" in message
    assert PLATFORM in message and OVERRIDE_ENV in message


def test_the_platform_acknowledgement_resolves(monkeypatch):
    monkeypatch.setenv(PLATFORM, "on")
    assert resolve_answerer() is not None


def test_the_per_caller_override_resolves_alone(monkeypatch):
    """An operator may reasonably allow batch egress (synthesis, prose) and withhold the
    interactive one, or the reverse."""
    monkeypatch.setenv(OVERRIDE_ENV, "on")
    assert resolve_answerer() is not None


def test_the_narrow_grant_survives_the_wire_not_just_the_resolve(monkeypatch):
    """`resolve_answerer()` succeeding is only half the claim. `post_json` runs its own consent
    check at the point of egress, so a narrow grant that resolves and then refuses would fail on
    the INTERACTIVE path with a transport-shaped error — the exact "unexplained failure at query
    time" this caller's raise-early posture exists to avoid."""
    import json
    import urllib.request

    monkeypatch.setenv(OVERRIDE_ENV, "on")

    class _Resp:
        def read(self):
            return json.dumps({"choices": [{"message": {"content": "an answer"}}]}).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **k: _Resp())
    answerer = resolve_answerer()
    assert answerer._post(f"{answerer.endpoint}/chat/completions", {}, {}, 5.0)["choices"]


def test_the_override_can_withhold_this_caller_from_a_platform_grant(monkeypatch):
    monkeypatch.setenv(PLATFORM, "on")
    monkeypatch.setenv(OVERRIDE_ENV, "off")
    with pytest.raises(ConsentError):
        resolve_answerer()


def test_a_missing_key_still_raises_its_own_error(monkeypatch):
    monkeypatch.delenv("EIQP_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="bearer token"):
        resolve_answerer()


def test_consent_error_is_catchable_as_a_runtimeerror(monkeypatch):
    """Callers with an existing `except RuntimeError` ladder keep working unchanged."""
    with pytest.raises(RuntimeError):
        resolve_answerer()
