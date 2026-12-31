"""Verify keyless authentication with a simulated credential provider."""
from __future__ import annotations

import sys

import pytest

from cognition.llm_transport import (AUTH_HEADERS, ENTRA_MODE, FOUNDRY_SCOPE, auth_header,
                                     auth_header_getter, chat_completions_url, entra_auth_header)
#: Private on purpose -- it is an implementation table, not API. Imported anyway because the
#: agreement between it and `AUTH_HEADERS` is exactly what no public surface exposes, and an
#: invariant only one of the two dicts is asserted against is the one a half-added mode slips past.
from cognition.llm_transport.transport import _ROUTE_PATHS


class _Token:
    def __init__(self, token):
        self.token = token


class _Credential:
    """A stub `DefaultAzureCredential`: hands out `tokens` in order, then repeats the last."""

    def __init__(self, *tokens):
        self.tokens = list(tokens) or [None]
        self.scopes = []

    def get_token(self, scope):
        self.scopes.append(scope)
        token = self.tokens[min(len(self.scopes), len(self.tokens)) - 1]
        return _Token(token) if token is not None else None


def _factory(*tokens):
    """A credential factory and a call counter -- the counter is what the laziness cases assert."""
    made = []

    def make():
        made.append(_Credential(*tokens))
        return made[-1]

    return make, made


# ------------------------------------------------------------------ the header it produces

def test_the_token_rides_as_a_bearer_and_no_key_header_appears():
    """Entra auth is `Authorization: Bearer <token>` against the resource's own data plane -- the
    `api-key` header is the thing this mode exists NOT to send."""
    make, _ = _factory("tok-1")
    headers = entra_auth_header(credential_factory=make)()
    assert headers["Authorization"] == "Bearer tok-1"
    assert headers["Content-Type"] == "application/json"
    assert "api-key" not in headers


def test_the_default_audience_is_the_data_plane_scope():
    """An audience, not an address: every Foundry resource in the commercial cloud shares it."""
    make, made = _factory("tok-1")
    entra_auth_header(credential_factory=make)()
    assert made[0].scopes == [FOUNDRY_SCOPE] == ["https://cognitiveservices.azure.com/.default"]


def test_a_scope_override_reaches_the_credential():
    """The keyword exists for the one deployment where the audience differs -- a sovereign cloud."""
    make, made = _factory("tok-1")
    entra_auth_header(scope="https://cognitiveservices.azure.us/.default",
                      credential_factory=make)()
    assert made[0].scopes == ["https://cognitiveservices.azure.us/.default"]


# ------------------------------------------------------------------ the getter shape

def test_the_getter_re_asks_every_call_so_refresh_needs_no_timer():
    """THE reason this is a getter and not a token. Every request asks again, so refresh needs no
    timer, no cache invalidation and no expiry bookkeeping -- and a token resolved once at build
    time would authenticate fine and 401 an hour later, on a process healthy all day."""
    make, made = _factory("tok-1", "tok-2")
    headers = entra_auth_header(credential_factory=make)
    assert headers()["Authorization"] == "Bearer tok-1"
    assert headers()["Authorization"] == "Bearer tok-2"
    # ONE credential, asked twice -- not two credentials. `DefaultAzureCredential` is what caches
    # and refreshes; rebuilding it per request would throw that away and re-reach for IMDS.
    assert len(made) == 1 and len(made[0].scopes) == 2


def test_the_credential_is_not_built_until_the_first_call():
    """Constructing one reaches for IMDS, and a resolver deciding WHAT to build should not do
    network work while it is still deciding."""
    make, made = _factory("tok-1")
    getter = entra_auth_header(credential_factory=make)
    assert made == [], "the credential was built at composition time, not on first use"
    getter()
    assert len(made) == 1


def test_the_azure_sdk_is_not_imported_by_selecting_this_module():
    """The laziness criterion, stated as an assertion: a deployment that never takes the default
    credential path never loads the SDK -- which is what lets `azure-identity` stay an extra."""
    if "azure.identity" in sys.modules:            # a preimport would make this vacuous
        pytest.skip("azure.identity was already imported by something else in this session")
    make, _ = _factory("tok-1")
    entra_auth_header(credential_factory=make)()
    assert "azure.identity" not in sys.modules


# ------------------------------------------------------------------ how it fails

def test_a_missing_extra_names_the_extra_and_the_install():
    """A `None` entry in `sys.modules` makes the lazy import raise deterministically whether or not
    the SDK is installed, so the guard's message is really tested rather than assumed."""
    import cognition.llm_transport.transport as transport

    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "azure.identity", None)
        with pytest.raises(ModuleNotFoundError, match=r"llm-transport\[azure\]"):
            transport._default_credential()


def test_an_empty_token_names_the_two_things_that_are_actually_wrong(monkeypatch):
    """No federated credential, or an identity with no data-plane role. Those are the two causes,
    and a message that names them is the difference between a fix and a bisect."""
    monkeypatch.setenv("AZURE_CLIENT_ID", "00000000-dead-beef-0000-000000000000")
    make, _ = _factory(None)
    with pytest.raises(RuntimeError) as excinfo:
        entra_auth_header(credential_factory=make)()
    message = str(excinfo.value)
    assert "not federated to 00000000-dead-beef-0000-000000000000" in message
    assert "Cognitive Services OpenAI User" in message


def test_an_absent_client_id_still_produces_a_readable_message(monkeypatch):
    """"(no AZURE_CLIENT_ID set)" is itself the diagnosis on a pod the webhook never touched."""
    monkeypatch.delenv("AZURE_CLIENT_ID", raising=False)
    make, _ = _factory(None)
    with pytest.raises(RuntimeError, match=r"no AZURE_CLIENT_ID set"):
        entra_auth_header(credential_factory=make)()


def test_the_default_credential_path_passes_the_injected_client_id(monkeypatch):
    """The default path itself, with a recording stand-in for the SDK: `AZURE_CLIENT_ID` becomes
    `managed_identity_client_id`, when a client ID is available. The
    workload-identity webhook injects that variable, so this is the shape that actually deploys."""
    import types

    import cognition.llm_transport.transport as transport

    seen = {}

    class _Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setenv("AZURE_CLIENT_ID", "client-abc")
    monkeypatch.setitem(sys.modules, "azure", types.ModuleType("azure"))
    monkeypatch.setitem(sys.modules, "azure.identity",
                        types.SimpleNamespace(DefaultAzureCredential=_Recorder))
    assert isinstance(transport._default_credential(), _Recorder)
    assert seen == {"managed_identity_client_id": "client-abc"}

    seen.clear()
    monkeypatch.delenv("AZURE_CLIENT_ID")
    transport._default_credential()
    assert seen == {}, "no client id known, so no keyword -- DefaultAzureCredential's own default"


def test_an_explicit_client_id_beats_the_environment_through_the_default_path(monkeypatch):
    """`entra_auth_header(client_id=...)` -> `_default_credential(client_id)` is the ONE line of
    the default path that injecting a `credential_factory` never exercises, and the precedence it
    encodes (`client_id or AZURE_CLIENT_ID`) is what a caller that already holds the id relies on.
    Asserted end to end, from the getter rather than from `_default_credential`, because the
    composition is the untested part -- not the resolution."""
    import types

    seen = {}

    class _Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def get_token(self, _scope):
            return _Token("tok-from-the-default-path")

    monkeypatch.setenv("AZURE_CLIENT_ID", "from-the-webhook")
    monkeypatch.setitem(sys.modules, "azure", types.ModuleType("azure"))
    monkeypatch.setitem(sys.modules, "azure.identity",
                        types.SimpleNamespace(DefaultAzureCredential=_Recorder))
    headers = entra_auth_header(client_id="from-the-caller")()
    assert seen == {"managed_identity_client_id": "from-the-caller"}
    assert headers["Authorization"] == "Bearer tok-from-the-default-path"


# ------------------------------------------------------------------ the other modes

def test_auth_headers_holds_exactly_the_stored_key_modes():
    """`AUTH_HEADERS` holds exactly the modes whose credential is a STORED STRING, which is why
    `auth_header` cannot serve the keyless one. Asserted by equality rather than by absence, so
    adding or removing a mode has to come here and say so -- which is how the gateway-fronted
    mode's removal was made visible rather than inferred."""
    assert sorted(AUTH_HEADERS) == ["azure", "bearer"]
    assert AUTH_HEADERS == {"azure": "api-key", "bearer": "Authorization"}
    assert auth_header("k", mode="azure")["api-key"] == "k"
    assert auth_header("k", mode="bearer")["Authorization"] == "Bearer k"


def test_route_paths_holds_exactly_the_same_modes_and_nothing_extra():
    """The pin `AUTH_HEADERS` had and `_ROUTE_PATHS` did not.

    A mode is TWO entries -- a header and a route -- and until now only the first was asserted, so
    the module's claim that a mode "came out by touching this dict, its route entry, and two test
    files" was true of the dict and unenforced for the route. Half a mode is the worse failure:
    `chat_completions_url` refuses an unknown mode by a lookup MISS on THIS dict -- surfaced as
    `ValueError`, not the `KeyError` the miss starts as, since the lookup catches and re-raises
    `from None` -- so a route entry added alone stops that refusal and starts routing a mode
    `auth_header` cannot authenticate. Naming the type the CALLER sees, because the parametrized
    refusal case below asserts on it and a reader following "KeyError" would write the wrong one.

    Asserted as set AGREEMENT rather than as a second literal list, so it cannot drift into
    agreeing with a stale copy of itself: the keys are `AUTH_HEADERS` plus the one keyless mode,
    by construction, and any mode added or removed has to be added or removed in both places or
    this fails. That is the property, and the equality below is what makes the retired
    gateway-fronted mode's route unrestorable in one line."""
    assert set(_ROUTE_PATHS) == set(AUTH_HEADERS) | {ENTRA_MODE}
    assert _ROUTE_PATHS == {"azure": "/openai/v1/chat/completions",
                            "bearer": "/chat/completions",
                            ENTRA_MODE: "/openai/v1/chat/completions"}


@pytest.mark.parametrize("stale", ["apim", "stub"])
def test_a_retired_and_a_never_valid_mode_are_both_refused_by_the_public_surface(stale):
    """Through `chat_completions_url` rather than the dict, because that is where a half-restored
    mode would first do damage -- and paired with a value that was NEVER a mode, so a restored
    `apim` route diverges from `stub` in the one assertion that would notice."""
    with pytest.raises(ValueError, match="unknown auth mode"):
        chat_completions_url("https://h.openai.azure.com", mode=stale)


def test_auth_header_refuses_the_keyless_mode_and_points_at_the_getter():
    """Refused BY NAME rather than as an unknown mode: another `AUTH_HEADERS` entry would have
    built a well-formed header out of a stored key, in the mode that exists to store nothing."""
    with pytest.raises(ValueError, match="has no static key") as excinfo:
        auth_header("k", mode=ENTRA_MODE)
    assert "entra_auth_header()" in str(excinfo.value)


def test_the_keyless_route_is_the_direct_resource_route():
    """Same destination as `azure` -- the mode changes who validates the credential, not where the
    request goes -- and the portal's own doubled shape still normalizes."""
    assert chat_completions_url("https://res.openai.azure.com", mode=ENTRA_MODE) == \
        "https://res.openai.azure.com/openai/v1/chat/completions"
    assert chat_completions_url("https://res.openai.azure.com/openai/v1", mode=ENTRA_MODE) == \
        chat_completions_url("https://res.openai.azure.com", mode="azure")


# ------------------------------------------------------------------ one shape for every mode

@pytest.mark.parametrize("mode", ["azure", "bearer"])
def test_a_static_mode_gets_a_constant_getter(mode):
    """The static modes join the getter shape by returning a constant, so a caller composes
    against ONE shape and selecting the keyless mode is a one-line change rather than a branch."""
    getter = auth_header_getter(mode, "k")
    assert getter() == auth_header("k", mode=mode)
    assert getter() == getter()


def test_a_static_getter_hands_out_a_copy():
    """A caller adding a header of its own must not reach the next request."""
    getter = auth_header_getter("bearer", "k")
    getter()["X-Caller"] = "mine"
    assert "X-Caller" not in getter()


def test_the_keyless_mode_gets_the_re_asking_getter():
    make, made = _factory("tok-1", "tok-2")
    getter = auth_header_getter(ENTRA_MODE, credential_factory=make)
    assert getter()["Authorization"] == "Bearer tok-1"
    assert getter()["Authorization"] == "Bearer tok-2"
    assert len(made) == 1


def test_an_unknown_mode_fails_where_the_config_is_resolved():
    """Eagerly, not inside the returned getter: a bad mode should fail while the configuration is
    being read, not on the first request minutes into a sweep."""
    with pytest.raises(ValueError, match="unknown auth mode"):
        auth_header_getter("gateway-guess", "k")


def test_a_static_mode_without_a_key_is_refused():
    """Only the keyless mode mints its own credential; the others silently sending "None" as a key
    would be a 401 whose cause is three files away."""
    with pytest.raises(ValueError, match="needs a static key"):
        auth_header_getter("bearer")


@pytest.mark.parametrize("mode", ["azure", "bearer"])
def test_an_empty_key_is_refused_here_and_not_at_the_401(mode):
    """`os.getenv("..._LLM_API_KEY", "")` is the shape that produces this, and `""` would build a
    WELL-FORMED header -- `Authorization: Bearer ` -- so the failure would land as a 401 at request
    time rather than where the configuration is read. Falsy, not just `None`, is what the eager
    check has to mean for it to be worth having."""
    with pytest.raises(ValueError, match="needs a static key"):
        auth_header_getter(mode, "")


def test_the_keyless_mode_ignores_a_leftover_key_rather_than_refusing_it():
    """The asymmetry with `auth_header`, which refuses `entra` by NAME: there a stored key would
    become the header, here it cannot. A caller resolving both from configuration must stay a
    one-line change when an operator names the keyless mode, so a stale key in the environment
    does not get to break it."""
    make, made = _factory("tok-1")
    getter = auth_header_getter(ENTRA_MODE, "a-stale-key", credential_factory=make)
    assert getter()["Authorization"] == "Bearer tok-1"
    assert len(made) == 1
