"""Enable consent for mocked requests. Consent tests set their own flags."""
from __future__ import annotations

import pytest

_CONSENT_ENV = ("AUGENTA_ALLOW_EXTERNAL_MODEL", "EIQP_ALLOW_EXTERNAL_MODEL")


@pytest.fixture(autouse=True)
def _external_model_consent(monkeypatch, request):
    for var in _CONSENT_ENV:
        monkeypatch.delenv(var, raising=False)
    if "consent" not in request.node.fspath.basename:
        monkeypatch.setenv("AUGENTA_ALLOW_EXTERNAL_MODEL", "on")
