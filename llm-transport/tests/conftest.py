"""Consent defaults for this package's suites.

`post_json` enforces the tenancy-boundary consent control at the point of egress (see
`consent.py`), and these tests stub the request-opening seam rather than `post_json` itself --
so the real `post_json` runs and the gate is live. That is the backstop doing exactly its job:
it cannot be routed around by a caller that forgot to ask, and a test is such a caller.

The transport suite is about MECHANICS (endpoint shapes, auth headers, retry classification,
backoff), not about consent, so it acknowledges once here rather than repeating the setup in
forty tests. `test_consent.py` opts back OUT per test, because there the flag IS the subject.

Deliberately an explicit acknowledgement rather than a monkeypatch of the check: a test that
neuters the gate stops proving the gate is wired, and this file would then be the one place a
regression could hide.
"""
from __future__ import annotations

import pytest

from cognition.llm_transport.consent import PLATFORM_ENV

#: Every variable that can grant egress, cleared before each test so a developer's exported
#: value cannot change what a test proves (the seal ng-engine's own conftest applies to keys).
_CONSENT_ENV = (PLATFORM_ENV, "WPC_P_ALLOW_EXTERNAL_MODEL", "NEUROGENESIS_ALLOW_EXTERNAL_MODEL",
                "EIQP_ALLOW_EXTERNAL_MODEL", "ANNOTATOR_ALLOW_EXTERNAL_MODEL")


@pytest.fixture(autouse=True)
def _consent_env(monkeypatch, request):
    for var in _CONSENT_ENV:
        monkeypatch.delenv(var, raising=False)
    # `test_consent.py` drives the flag itself; everything else gets a clean acknowledgement.
    if not request.node.fspath.basename.startswith("test_consent"):
        monkeypatch.setenv(PLATFORM_ENV, "on")
