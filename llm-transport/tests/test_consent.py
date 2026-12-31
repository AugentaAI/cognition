"""The tenancy-boundary consent control: precedence, default-deny, and the egress backstop.

This file drives the consent env itself (see `conftest._consent_env`), because here the flag IS
the subject rather than incidental setup.
"""
from __future__ import annotations

import json
import urllib.request

import pytest

from cognition.llm_transport import entra_auth_header, post_json
from cognition.llm_transport.consent import (FIRST_PARTY, LOCAL, PLATFORM_ENV, THIRD_PARTY,
                                             ConsentError, acknowledgement_required,
                                             classify_destination, external_model_allowed,
                                             require_external_model,
                                             warn_external_model_blocked)

OVERRIDE = "WPC_P_ALLOW_EXTERNAL_MODEL"


class _StubCredential:
    """A workload identity that mints a token, standing in for `DefaultAzureCredential` so the
    keyless case below needs neither `azure-identity` nor a Foundry deployment."""

    def get_token(self, _scope):
        return type("_T", (), {"token": "minted-not-stored"})()


# ------------------------------------------------------------------ default-deny

def test_nothing_set_is_denied():
    """A deployment that has never heard of this control cannot egress. Default-deny is the
    whole point: the failure being guarded against is a credential seeded for one purpose
    silently enabling egress for another."""
    assert external_model_allowed() is False
    assert external_model_allowed(override_env=OVERRIDE) is False


@pytest.mark.parametrize("value", ["1", "true", "yes", "TRUE", "enabled", "ON!", " "])
def test_only_an_explicit_on_counts(monkeypatch, value):
    """`_flag`'s discipline, applied to a consent flag: an unrecognized value lands on the NAMED
    default, and for consent that default must be "not acknowledged". A truthy-looking "1" must
    not cross a data boundary on the strength of a guess."""
    monkeypatch.setenv(PLATFORM_ENV, value)
    assert external_model_allowed() is False


@pytest.mark.parametrize("value", ["on", "ON", " On "])
def test_on_is_case_and_whitespace_insensitive(monkeypatch, value):
    monkeypatch.setenv(PLATFORM_ENV, value)
    assert external_model_allowed() is True


# ------------------------------------------------------------------ precedence

def test_the_platform_flag_covers_a_caller_with_no_override_of_its_own(monkeypatch):
    monkeypatch.setenv(PLATFORM_ENV, "on")
    assert external_model_allowed(override_env=OVERRIDE) is True


def test_an_override_set_to_off_beats_a_platform_on(monkeypatch):
    """THE reason precedence is tri-state rather than a boolean OR. An override exists to
    WITHHOLD one caller from a blanket acknowledgement -- if a platform "on" won, the override
    could only ever widen access, which is the opposite of what it is for."""
    monkeypatch.setenv(PLATFORM_ENV, "on")
    monkeypatch.setenv(OVERRIDE, "off")
    assert external_model_allowed(override_env=OVERRIDE) is False


def test_an_override_set_to_on_grants_without_the_platform_flag(monkeypatch):
    """The narrow grant: acknowledge ONE caller without opening the others."""
    monkeypatch.setenv(OVERRIDE, "on")
    assert external_model_allowed(override_env=OVERRIDE) is True
    assert external_model_allowed() is False, "other callers stay denied"


@pytest.mark.parametrize("value", ["", "   "])
def test_an_empty_override_falls_through_rather_than_denying(monkeypatch, value):
    """Empty is what a declared-but-unfilled deploy param renders as -- no operator intent to
    read. Treating it as a DENIAL would let an unfilled param silently veto a deliberate
    platform-wide acknowledgement."""
    monkeypatch.setenv(PLATFORM_ENV, "on")
    monkeypatch.setenv(OVERRIDE, value)
    assert external_model_allowed(override_env=OVERRIDE) is True


# ------------------------------------------------------------------ the two postures

def test_require_raises_with_an_actionable_message():
    with pytest.raises(ConsentError) as excinfo:
        require_external_model("test-caller", override_env=OVERRIDE, detail="turn text")
    message = str(excinfo.value)
    assert "test-caller" in message and "turn text" in message
    assert PLATFORM_ENV in message and OVERRIDE in message
    assert "Ollama" in message, "the local alternative that needs no consent must be named"
    # Each variable carries its own `=on`. A single trailing one rendered the no-override case
    # as "<PLATFORM>=on=on" — an instruction nobody can paste.
    assert f"{PLATFORM_ENV}=on" in message and f"{OVERRIDE}=on" in message
    assert "=on=on" not in message


def test_the_message_is_pastable_when_the_caller_has_no_override():
    with pytest.raises(ConsentError) as excinfo:
        require_external_model("test-caller")
    assert f"set {PLATFORM_ENV}=on." in str(excinfo.value)


def test_require_is_a_runtimeerror_subclass():
    """Callers catching RuntimeError also catch ConsentError."""
    assert issubclass(ConsentError, RuntimeError)


def test_require_is_silent_once_acknowledged(monkeypatch):
    monkeypatch.setenv(PLATFORM_ENV, "on")
    require_external_model("test-caller")            # does not raise


def test_warn_names_the_flag_and_the_consequence(capsys):
    warn_external_model_blocked("test-caller", override_env=OVERRIDE,
                                consequence="the layer is disabled")
    err = capsys.readouterr().err
    assert PLATFORM_ENV in err and OVERRIDE in err
    assert "the layer is disabled" in err, "silence is indistinguishable from 'not configured'"


# ------------------------------------------------------------------ the egress backstop

def _urlopen_should_not_run(*a, **k):
    raise AssertionError("post_json reached the network without an acknowledgement")


def test_post_json_refuses_without_consent(monkeypatch):
    """Defense in depth: every caller is expected to check at RESOLVE time, but that expectation
    is exactly the kind a fourth caller forgets. This is where the bytes leave, so a check here
    cannot be routed around by omission."""
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", _urlopen_should_not_run)
    with pytest.raises(ConsentError):
        post_json("https://example.test/v1/chat/completions", {}, {}, 5.0)


def test_post_json_proceeds_once_acknowledged(monkeypatch):
    monkeypatch.setenv(PLATFORM_ENV, "on")

    class _Resp:
        def read(self):
            return json.dumps({"ok": True}).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **k: _Resp())
    assert post_json("https://example.test/v1/chat/completions", {}, {}, 5.0) == {"ok": True}


def test_local_only_needs_no_acknowledgement(monkeypatch):
    """A LOCAL daemon (Ollama) crosses no tenancy boundary. Requiring consent for it would train
    operators to set the flag reflexively, defeating the control on the calls that need it."""
    class _Resp:
        def read(self):
            return json.dumps({"ok": True}).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **k: _Resp())
    assert post_json("http://127.0.0.1:11434/api/chat", {}, {}, 5.0,
                     local_only=True) == {"ok": True}


# ------------------------------------------------------------ the backstop applies precedence

class _OkResp:
    def read(self):
        return json.dumps({"ok": True}).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_post_json_honors_a_narrow_per_caller_grant(monkeypatch):
    """The transport honors a caller-specific grant without a shared setting."""
    monkeypatch.delenv(PLATFORM_ENV, raising=False)
    monkeypatch.setenv(OVERRIDE, "on")
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **k: _OkResp())
    assert post_json("https://example.test/v1/chat/completions", {}, {}, 5.0,
                     override_env=OVERRIDE) == {"ok": True}


def test_post_json_honors_an_override_set_to_off_over_a_platform_grant(monkeypatch):
    """The withhold direction, enforced at the wire too: a caller taught its own override name
    cannot be re-widened by the platform flag it was explicitly excluded from. This is the one a
    platform-only backstop would silently admit, which would make the withholding advisory."""
    monkeypatch.setenv(PLATFORM_ENV, "on")
    monkeypatch.setenv(OVERRIDE, "off")
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", _urlopen_should_not_run)
    with pytest.raises(ConsentError):
        post_json("https://example.test/v1/chat/completions", {}, {}, 5.0, override_env=OVERRIDE)


def test_an_unset_override_still_falls_through_to_the_platform_grant(monkeypatch):
    """The complement of the withhold case: naming an override must not make the PLATFORM flag
    stop working for that caller. An unset override is absence of intent, not a denial."""
    monkeypatch.setenv(PLATFORM_ENV, "on")
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **k: _OkResp())
    assert post_json("https://example.test/v1/chat/completions", {}, {}, 5.0,
                     override_env=OVERRIDE) == {"ok": True}


def test_a_caller_that_names_no_override_still_default_denies(monkeypatch):
    """`override_env=None` is the fourth-caller case: it must fall back to the platform flag
    alone, never to "allowed"."""
    monkeypatch.delenv(PLATFORM_ENV, raising=False)
    monkeypatch.setenv(OVERRIDE, "on")            # someone else's grant is not this caller's
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", _urlopen_should_not_run)
    with pytest.raises(ConsentError):
        post_json("https://example.test/v1/chat/completions", {}, {}, 5.0)


# ------------------------------------------------------- remote destinations

#: What the Foundry portal hands an operator, in the shapes `normalize_endpoint` exists to
#: un-mangle. Classification reads the parsed HOSTNAME, so every one of these lands the same way
#: whatever route is stuck on the end of it.
FOUNDRY_URLS = ("https://res.openai.azure.com/openai/v1/chat/completions",
                "https://sample.cognitiveservices.azure.com/openai/v1/chat/completions",
                "https://SAMPLE.services.ai.azure.com/openai/v1",
                "https://res.inference.ai.azure.com/chat/completions")

FOUNDRY_URL = FOUNDRY_URLS[0]


@pytest.mark.parametrize("url", FOUNDRY_URLS)
def test_a_foundry_endpoint_classifies_first_party(url):
    assert classify_destination(url) == FIRST_PARTY


@pytest.mark.parametrize("url", [
    "https://openrouter.ai/api/v1/chat/completions",
    "https://gateway.example.test/chat/completions",
    "https://sample.azure-api.net/chat/completions",
    "not a url at all",
    "",
])
def test_everything_else_classifies_third_party(url):
    """The fail-closed default. An unparseable destination in particular must not fall out of the
    classification into something exempt -- there is no class here that grants anything, and that
    is on purpose."""
    assert classify_destination(url) == THIRD_PARTY


@pytest.mark.parametrize("url", [
    "https://evil.test/?next=https://res.openai.azure.com",
    "https://evil.test/res.openai.azure.com/chat/completions",
    "https://res.openai.azure.com.evil.test/chat/completions",
    "https://res.openai.azure.com@evil.test/chat/completions",   # userinfo, not the host
])
def test_the_class_is_read_from_the_hostname_not_the_string(url):
    """A path, a query, a look-alike suffix, or a USERINFO segment must not buy the first-party
    label. Nothing hangs on it today -- both classes are refused identically -- but a class is a
    claim about who is on the far end, and a claim a query string can forge is not worth printing
    to an operator. The userinfo case is the sharpest of the four: `https://<first-party-looking
    host>@evil.test/` is the one shape that reads as first-party to a human skimming the string,
    which is exactly why `_host` asks the parser for the hostname rather than searching the URL."""
    assert classify_destination(url) == THIRD_PARTY


def test_first_party_is_not_exempt():
    """Both remote destination classes require explicit consent."""
    assert acknowledgement_required(FIRST_PARTY) is True
    assert acknowledgement_required(THIRD_PARTY) is True
    assert acknowledgement_required(LOCAL) is False


def test_an_unknown_class_needs_consent_by_default():
    """Only LOCAL is exempt."""
    assert acknowledgement_required("entra-workload-identity") is True


def test_the_local_exemption_is_not_extended_to_foundry():
    """The two precedents must not sit side by side implying one rule. `local_only` rests on a fact
    about THIS PROCESS (the bytes do not leave the machine); "in our tenant" is a claim about who
    owns a remote resource that no hostname evidences -- `*.openai.azure.com` is issued to every
    Azure customer, so an exemption on that shape would be opened by a mispaste."""
    assert classify_destination(FOUNDRY_URL) != LOCAL
    assert classify_destination(FOUNDRY_URL, local_only=True) == LOCAL, (
        "local_only stays the CALLER's assertion -- OLLAMA_HOST may be the compose sidecar "
        "'http://ollama:11434', which no URL check can tell from a remote host")


@pytest.mark.parametrize("url", [FOUNDRY_URL, "https://openrouter.ai/api/v1/chat/completions"])
def test_the_wire_refuses_both_remote_classes_without_consent(monkeypatch, url):
    """Misclassification cannot GRANT egress: both non-local classes are refused identically, which
    is what makes the suffix list safe to be approximate. It chooses the message, never the
    outcome."""
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", _urlopen_should_not_run)
    with pytest.raises(ConsentError):
        post_json(url, {}, {}, 5.0)


def test_a_foundry_endpoint_proceeds_once_acknowledged(monkeypatch):
    """Granting consent permits a remote request."""
    monkeypatch.setenv(PLATFORM_ENV, "on")
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **k: _OkResp())
    assert post_json(FOUNDRY_URL, {}, {}, 5.0) == {"ok": True}


def test_a_foundry_endpoint_honors_an_override_set_to_off(monkeypatch):
    """A caller-specific denial takes precedence."""
    monkeypatch.setenv(PLATFORM_ENV, "on")
    monkeypatch.setenv(OVERRIDE, "off")
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", _urlopen_should_not_run)
    with pytest.raises(ConsentError):
        post_json(FOUNDRY_URL, {}, {}, 5.0, override_env=OVERRIDE)


def test_a_foundry_endpoint_honors_a_narrow_per_caller_grant(monkeypatch):
    """And the widening direction: "allow this one caller alone" reaches the wire at a first-party
    endpoint, so resolve time and the backstop still agree in both directions."""
    monkeypatch.delenv(PLATFORM_ENV, raising=False)
    monkeypatch.setenv(OVERRIDE, "on")
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **k: _OkResp())
    assert post_json(FOUNDRY_URL, {}, {}, 5.0, override_env=OVERRIDE) == {"ok": True}


def test_a_keyless_credential_is_not_consent(monkeypatch):
    """Keyless authentication and static credentials require the same consent."""
    monkeypatch.delenv(PLATFORM_ENV, raising=False)
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", _urlopen_should_not_run)
    headers = entra_auth_header(credential_factory=lambda: _StubCredential())()
    assert headers["Authorization"] == "Bearer minted-not-stored"
    with pytest.raises(ConsentError, match="model deployment in your own cloud tenant"):
        post_json(FOUNDRY_URL, {}, headers, 5.0)


def test_local_only_still_needs_no_acknowledgement_at_any_url(monkeypatch):
    """The caller can explicitly attest to a local model."""
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **k: _OkResp())
    assert post_json("http://ollama:11434/api/chat", {}, {}, 5.0, local_only=True) == {"ok": True}


# ---------------------------------------------------------------- what the operator reads

def test_the_first_party_message_does_not_call_our_own_tenant_third_party():
    """Describe the remote boundary without assuming who owns the endpoint."""
    with pytest.raises(ConsentError) as excinfo:
        require_external_model("test-caller", detail="turn text", destination=FIRST_PARTY)
    message = str(excinfo.value)
    assert "your own cloud tenant" in message
    assert "cannot verify resource ownership" in message
    assert "third-party" not in message


@pytest.mark.parametrize("destination", [None, FIRST_PARTY, THIRD_PARTY])
def test_every_class_keeps_the_message_invariants(destination):
    """Give callers the applicable setting and a local alternative."""
    with pytest.raises(ConsentError) as excinfo:
        require_external_model("test-caller", override_env=OVERRIDE, detail="turn text",
                               destination=destination)
    message = str(excinfo.value)
    assert "EXTERNAL model API" in message
    assert "Ollama" in message
    assert f"{PLATFORM_ENV}=on" in message and f"{OVERRIDE}=on" in message
    assert "=on=on" not in message


def test_an_unresolved_destination_reads_exactly_as_it_always_did():
    """Use a neutral explanation when there is no endpoint yet."""
    with pytest.raises(ConsentError) as excinfo:
        require_external_model("test-caller", detail="turn text")
    message = str(excinfo.value)
    assert "test-caller would send tenant-derived text to an EXTERNAL model API (turn text). This" \
           in message


def test_the_wire_hands_the_class_it_computed_to_the_message(monkeypatch):
    """Verify the class-specific explanation through post_json."""
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", _urlopen_should_not_run)
    with pytest.raises(ConsentError) as excinfo:
        post_json(FOUNDRY_URL, {}, {}, 5.0)
    assert "your own cloud tenant" in str(excinfo.value)
    assert "processes text remotely" in str(excinfo.value)


def test_the_wire_does_not_hand_a_shared_gateway_the_first_party_wording(monkeypatch):
    """The other direction, and the reason the branch is a branch: OpenRouter is not in our tenant,
    and telling an operator it is would be the same credibility loss in reverse."""
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", _urlopen_should_not_run)
    with pytest.raises(ConsentError) as excinfo:
        post_json("https://openrouter.ai/api/v1/chat/completions", {}, {}, 5.0)
    assert "your own cloud tenant" not in str(excinfo.value)
