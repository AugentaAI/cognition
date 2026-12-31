"""NG LLM prose layer — the OpenAI-compatible transport (OpenRouter by default).

All offline: the HTTP seam (`_http_post_json`) is monkeypatched, so no network is touched.
Verifies the request shape (`{base}/chat/completions`, `Authorization: Bearer`, `reasoning_effort`,
NO `temperature`), the model/effort/timeout config, the never-raises "" degradation, and the
disabled/half-configured states.
"""
import time as real_time
import urllib.error

import pytest

from cognition.llm_transport import TransportError
from cognition.ng_engine import llm
from cognition.ng_engine.llm import (DEFAULT_ENDPOINT, DEFAULT_MODEL,
                                     DEFAULT_REASONING_EFFORT, build_llm,
                                     build_llm_summarizer_from_env)

ENDPOINT = "NEUROGENESIS_LLM_ENDPOINT"
API_KEY = "NEUROGENESIS_LLM_API_KEY"
LEGACY_ENDPOINT = "NEUROGENESIS_LLM_AZURE_ENDPOINT"
LEGACY_KEY = "NEUROGENESIS_LLM_AZURE_API_KEY"
DEFAULT_URL = f"{DEFAULT_ENDPOINT}/chat/completions"


@pytest.fixture
def llm_env(monkeypatch):
    """Configure a key while exercising the default endpoint."""
    monkeypatch.setenv(API_KEY, "sk-test")
    monkeypatch.delenv(ENDPOINT, raising=False)
    monkeypatch.delenv("NEUROGENESIS_LLM_MODEL", raising=False)
    monkeypatch.delenv("NEUROGENESIS_LLM_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("NEUROGENESIS_LLM_TIMEOUT", raising=False)
    monkeypatch.delenv("NEUROGENESIS_LLM_MAX_TOKENS", raising=False)
    monkeypatch.delenv("NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS", raising=False)
    monkeypatch.delenv("NEUROGENESIS_LLM_GATE", raising=False)


def _capture_post(monkeypatch, response):
    calls = []

    def fake_post(url, body, headers, timeout):
        calls.append({"url": url, "body": body, "headers": headers, "timeout": timeout})
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(llm, "_http_post_json", fake_post)
    return calls


def test_reasoning_effort_defaults_to_high_and_is_sent(llm_env, monkeypatch):
    """OpenRouter gets high reasoning for engram synthesis."""
    from cognition.ng_engine.llm import DEFAULT_REASONING_EFFORT
    assert DEFAULT_REASONING_EFFORT == "high"
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["body"]["reasoning"] == {"effort": "high"}


def test_request_shape(llm_env, monkeypatch):
    calls = _capture_post(monkeypatch, {
        "choices": [{"message": {"content": "  a grounded statement  "}}]})
    gen = build_llm()
    assert gen is not None
    assert gen("summarize these notes") == "a grounded statement"
    (call,) = calls
    assert call["url"] == DEFAULT_URL == "https://openrouter.ai/api/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer sk-test"
    # `Content-Type` comes from the shared `auth_header` now; urllib set it implicitly before.
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["body"]["model"] == DEFAULT_MODEL == "nvidia/nemotron-3.5-lightning"
    # The default slug includes the provider namespace.
    assert "/" in DEFAULT_MODEL
    assert call["body"]["messages"] == [{"role": "user", "content": "summarize these notes"}]
    assert call["body"]["reasoning"] == {"effort": "high"}
    assert call["body"]["provider"] == {"zdr": True, "data_collection": "deny", "only": ["coreweave", "deepinfra"], "order": ["coreweave", "deepinfra"], "allow_fallbacks": True}
    assert "reasoning_effort" not in call["body"]
    assert "temperature" not in call["body"]                 # reasoning models reject it
    # No output cap by default: the completion budget also pays for reasoning tokens, so a cap
    # would risk empty content the gate then rejects — tokens spent and prose lost.
    assert "max_tokens" not in call["body"]
    assert call["timeout"] is None                           # no timeout by default


def test_model_is_configurable(llm_env, monkeypatch):
    """The environment can override the default model."""
    monkeypatch.setenv("NEUROGENESIS_LLM_MODEL", "vendor/example-model")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["body"]["model"] == "vendor/example-model"


def test_model_argument_wins_over_env(llm_env, monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_MODEL", "vendor/from-env")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm("vendor/from-caller")("p")
    assert calls[0]["body"]["model"] == "vendor/from-caller"


@pytest.mark.parametrize("effort, expected", [
    ("medium", {"effort": "medium"}), ("none", {"enabled": False})])
def test_reasoning_effort_configurable(llm_env, monkeypatch, effort, expected):
    monkeypatch.setenv("NEUROGENESIS_LLM_REASONING_EFFORT", effort)
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["body"]["reasoning"] == expected


@pytest.mark.parametrize("bad", ["extreme", "minimal"])
def test_invalid_effort_falls_back_to_the_default(llm_env, monkeypatch, bad):
    """Unrecognized effort levels revert to the default."""
    monkeypatch.setenv("NEUROGENESIS_LLM_REASONING_EFFORT", bad)
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["body"]["reasoning"] == {"effort": "high"}


@pytest.mark.parametrize("response", [
    urllib.error.URLError("unreachable"),   # transport failure
    {},                                     # no choices
    {"choices": [{"message": {"content": None}}]},  # refusal-shaped null content
])
def test_never_raises(llm_env, monkeypatch, response):
    _capture_post(monkeypatch, response)
    monkeypatch.setattr(llm, "_failure_warned", False)
    assert build_llm()("p") == ""            # "" → no synthesis → extractive prose stands


def test_no_timeout_by_default(llm_env, monkeypatch):
    """unset means NO timeout. The shared transport's 30s default timed large
    high-reasoning engrams out three attempts running, and each fell back to the core's verbatim
    text. `None` is what reaches `urlopen` as "wait for the answer"."""
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["timeout"] is None


def test_timeout_env_is_an_opt_in_ceiling(llm_env, monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_TIMEOUT", "60")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["timeout"] == 60.0


@pytest.mark.parametrize("bad", ["0", "-5", "not-a-number", "inf", "nan"])
def test_nonsense_timeout_means_no_timeout(llm_env, monkeypatch, capsys, bad):
    """0/negative reaches urlopen and fails EVERY call — silent extractive prose. `inf` and `nan`
    fail the same way inside `socket.settimeout`, and `inf` is how an operator would spell "no
    timeout". Same treatment as an unparseable value: warn, send no timeout (never the 30s this
    removed)."""
    monkeypatch.setenv("NEUROGENESIS_LLM_TIMEOUT", bad)
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["timeout"] is None
    assert "NEUROGENESIS_LLM_TIMEOUT" in capsys.readouterr().err


# ---------------------------------------------------------------- the pass's prose budget

class _Clock:
    """Stands in for `llm.time`, so the budget can be spent without waiting for it."""
    def __init__(self, now=1000.0):
        self.now = now

    def monotonic(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(llm, "time", c)
    return c


def test_the_summarizer_caps_each_attempt_at_the_prose_budget(llm_env, monkeypatch, clock):
    """No per-request timeout is not no bound: prose runs before the fold commits, so an
    unanswered request must not be able to hold a pass until the Job deadline kills it."""
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    gen = build_llm_summarizer_from_env().generate
    clock.now += 300
    gen("p")
    assert calls[0]["timeout"] == llm.DEFAULT_PROSE_BUDGET_SECONDS - 300 == 1500


def test_a_per_request_ceiling_below_the_budget_still_wins(llm_env, monkeypatch, clock):
    monkeypatch.setenv("NEUROGENESIS_LLM_TIMEOUT", "60")
    monkeypatch.setenv("NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS", "120")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    gen = build_llm_summarizer_from_env().generate
    gen("p")
    clock.now += 100
    gen("p")
    assert [c["timeout"] for c in calls] == [60.0, 20.0]


def test_a_spent_budget_degrades_without_a_request(llm_env, monkeypatch, capsys, clock):
    """Once the budget is spent, the rest of the pass keeps extractive prose: "" with no network,
    warned ONCE per hook -- and each pass builds a fresh hook, so the next pass starts over."""
    monkeypatch.setenv("NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS", "10")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    gen = build_llm_summarizer_from_env().generate
    assert gen("p") == "x"
    clock.now += 11
    assert gen("p") == "" and gen("p") == ""
    assert len(calls) == 1, "a spent budget must not reach the network"
    assert capsys.readouterr().err.count("prose budget of 10s spent") == 1
    assert build_llm_summarizer_from_env().generate("p") == "x"      # the next pass: fresh budget
    assert len(calls) == 2


def test_a_direct_hook_has_no_budget(llm_env, monkeypatch, clock):
    """`build_llm()` also backs callers outside a fold pass; they keep an unbounded hook."""
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    gen = build_llm()
    clock.now += 10 ** 6
    assert gen("p") == "x" and calls[0]["timeout"] is None


def test_a_retry_that_cannot_fit_in_the_budget_is_not_slept_for(llm_env, monkeypatch, capsys,
                                                                 clock):
    """The gap the hand-rolled budget had (fixed by the shared `llm_transport.Deadline`):
    `retrying` knew nothing of it, so a retryable failure near the end of the budget still slept
    its backoff -- at least 0.5 s of real time -- before the next attempt noticed the budget was
    gone. Now the loop stops without sleeping. Measured on the REAL clock, which `clock` (this
    module's `time`) does not replace."""
    monkeypatch.setenv("NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS", "10")
    calls = []

    def slow_then_throttled(url, body, headers, timeout):
        calls.append(timeout)
        clock.now += 9.8                                # 0.2 s of budget left after this attempt
        raise TransportError("429", status=429, retryable=True)

    monkeypatch.setattr(llm, "_http_post_json", slow_then_throttled)
    gen = build_llm_summarizer_from_env().generate
    started = real_time.perf_counter()
    assert gen("p") == ""
    assert real_time.perf_counter() - started < 0.4, "slept a backoff the budget could not hold"
    assert calls == [10.0], "one attempt, then the loop stopped"
    assert "prose budget of 10s spent" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["0", "-5", "inf", "soon"])
def test_a_nonsense_budget_falls_back_to_the_default(llm_env, monkeypatch, capsys, clock, bad):
    monkeypatch.setenv("NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS", bad)
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm_summarizer_from_env().generate("p")
    assert calls[0]["timeout"] == llm.DEFAULT_PROSE_BUDGET_SECONDS
    assert "NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS" in capsys.readouterr().err


def test_max_tokens_cap_is_opt_in(llm_env, monkeypatch):
    """An explicit output limit uses the max_tokens field."""
    monkeypatch.setenv("NEUROGENESIS_LLM_MAX_TOKENS", "512")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["body"]["max_tokens"] == 512
    assert "max_completion_tokens" not in calls[0]["body"]


@pytest.mark.parametrize("bad", ["0", "-1", "not-a-number"])
def test_nonsense_max_tokens_sends_no_cap(llm_env, monkeypatch, bad):
    """A 0/negative/unparseable cap must not become a real cap — that would starve the reasoning
    budget and return empty content the gate rejects. Warn and send none."""
    monkeypatch.setenv("NEUROGENESIS_LLM_MAX_TOKENS", bad)
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert "max_tokens" not in calls[0]["body"]


@pytest.mark.parametrize("endpoint", ["http://openrouter.ai/api/v1",
                                      "HTTP://openrouter.ai/api/v1",
                                      "openrouter.ai/api/v1"])
def test_plaintext_endpoint_is_refused(monkeypatch, capsys, endpoint):
    """The bearer token rides in a header, so a non-https endpoint would put it on the wire in
    cleartext. Refuse the layer rather than downgrade it."""
    monkeypatch.setenv(ENDPOINT, endpoint)
    monkeypatch.setenv(API_KEY, "sk-test")
    assert build_llm() is None
    assert build_llm_summarizer_from_env() is None
    assert "https" in capsys.readouterr().err


@pytest.mark.parametrize("configured", [
    "https://openrouter.ai/api/v1",                              # the documented base
    "https://openrouter.ai/api/v1/",                             # trailing slash
    "https://openrouter.ai/api/v1/chat/completions",             # the full target URL, pasted
    "https://openrouter.ai/api/v1/chat/completions/",
    "https://openrouter.ai/api/v1/CHAT/COMPLETIONS",             # case-insensitive
    "https://openrouter.ai/api/v1?ref=abc",                      # a query picked up on the way
])
def test_the_one_surviving_paste_error_is_normalized(llm_env, monkeypatch, configured):
    """All of these must reach the same URL.

    Only one paste error is possible against a provider that publishes a single base and a single
    path: copying the full documented `.../chat/completions` into a variable that wants the base,
    which would POST to `.../chat/completions/chat/completions`. Stripping that tail (and any
    query) is the whole job — the Azure-era normalizer needed five rules and a warning branch."""
    monkeypatch.setenv(ENDPOINT, configured)
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["url"] == DEFAULT_URL


def test_a_custom_gateway_path_is_preserved(llm_env, monkeypatch):
    """Any OpenAI-compatible base works, not just OpenRouter's — a self-hosted gateway or a proxy
    keeps its path. Normalization strips only the documented `/chat/completions` tail, never the
    path itself, so pointing this layer somewhere else stays a config change."""
    monkeypatch.setenv(ENDPOINT, "https://gw.example/llm-proxy/v1")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["url"] == "https://gw.example/llm-proxy/v1/chat/completions"


def test_https_endpoint_is_accepted_case_insensitively(monkeypatch):
    monkeypatch.setenv(ENDPOINT, "HTTPS://openrouter.ai/api/v1")
    monkeypatch.setenv(API_KEY, "sk-test")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["url"] == "HTTPS://openrouter.ai/api/v1/chat/completions"


def test_unconfigured_is_off(monkeypatch):
    """No key ⇒ the layer is simply off (tests/CI); extractive prose stands."""
    monkeypatch.delenv(ENDPOINT, raising=False)
    monkeypatch.delenv(API_KEY, raising=False)
    assert build_llm() is None
    assert build_llm_summarizer_from_env() is None


def test_the_key_alone_enables_the_layer(monkeypatch):
    """THE ENABLING SIGNAL MOVED. It used to be the endpoint; there is a default for that now, so
    a key with no endpoint is a complete configuration rather than a half-configured mistake."""
    monkeypatch.setenv(API_KEY, "sk-test")
    monkeypatch.delenv(ENDPOINT, raising=False)
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    gen = build_llm()
    assert gen is not None
    gen("p")
    assert calls[0]["url"] == DEFAULT_URL


def test_openrouter_api_key_is_accepted_as_a_fallback(monkeypatch):
    """One variable can serve every LLM caller in the `cognition` namespace, which is the whole
    reason the fallback exists — three packages, three prefixes, one account."""
    monkeypatch.delenv(API_KEY, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fallback")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["headers"]["Authorization"] == "Bearer sk-or-fallback"
    # `Content-Type` comes from the shared `auth_header` now; urllib set it implicitly before.
    assert calls[0]["headers"]["Content-Type"] == "application/json"


def test_the_prefixed_key_wins_over_the_generic_one(monkeypatch):
    monkeypatch.setenv(API_KEY, "sk-specific")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-generic")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["headers"]["Authorization"] == "Bearer sk-specific"
    # `Content-Type` comes from the shared `auth_header` now; urllib set it implicitly before.
    assert calls[0]["headers"]["Content-Type"] == "application/json"


def test_endpoint_without_a_key_is_off_not_guessed(monkeypatch, capsys):
    """The one half-configured shape that still exists: an endpoint and no key is a mistake, not a
    choice. Disabled, and loud about which variable is missing."""
    monkeypatch.setenv(ENDPOINT, "https://openrouter.ai/api/v1")
    monkeypatch.delenv(API_KEY, raising=False)
    assert build_llm() is None
    assert build_llm_summarizer_from_env() is None
    assert API_KEY in capsys.readouterr().err


# ------------------------------------------------------------------ the Azure variables, retired

@pytest.mark.parametrize("legacy", [LEGACY_ENDPOINT, LEGACY_KEY])
def test_legacy_azure_variables_are_ignored_and_said_so(monkeypatch, capsys, legacy):
    """Warn about unused legacy settings without reusing their credentials."""
    monkeypatch.setenv(legacy, "https://model.example" if legacy == LEGACY_ENDPOINT
                       else "azure-key")
    monkeypatch.delenv(API_KEY, raising=False)
    assert build_llm() is None                      # the legacy value does NOT enable the layer
    err = capsys.readouterr().err
    assert legacy in err and "IGNORED" in err
    assert legacy.replace("_AZURE", "") in err      # ...and names the replacement


def test_a_legacy_pair_alongside_a_real_key_warns_but_uses_the_new_config(monkeypatch, capsys):
    """The migration case: both sets exported at once. The new variables win outright — the old
    ones cannot influence the endpoint, the header, or the model."""
    monkeypatch.setenv(LEGACY_ENDPOINT, "https://model.example")
    monkeypatch.setenv(LEGACY_KEY, "azure-key")
    monkeypatch.setenv(API_KEY, "sk-new")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    gen = build_llm()
    assert "IGNORED" in capsys.readouterr().err
    gen("p")
    assert calls[0]["url"] == DEFAULT_URL           # NOT the Azure host
    assert calls[0]["headers"]["Authorization"] == "Bearer sk-new"
    # `Content-Type` comes from the shared `auth_header` now; urllib set it implicitly before.
    assert calls[0]["headers"]["Content-Type"] == "application/json"


# ------------------------------------------------- model-family portability (the qwen/OR posture)

def test_an_explicit_effort_is_still_sent(llm_env, monkeypatch):
    """Opting in must work — a model known to accept the parameter still gets it."""
    monkeypatch.setenv("NEUROGENESIS_LLM_REASONING_EFFORT", "medium")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["body"]["reasoning"] == {"effort": "medium"}


def test_omit_is_a_first_class_value_not_an_error(llm_env, monkeypatch, capsys):
    """Setting it explicitly must NOT warn — "omit" is a supported choice, not a bad value."""
    monkeypatch.setenv("NEUROGENESIS_LLM_REASONING_EFFORT", "omit")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert "reasoning_effort" not in calls[0]["body"]
    assert "invalid" not in capsys.readouterr().err


def test_the_model_is_still_env_overridable(llm_env, monkeypatch):
    """Swapping the default must not remove the ability to point at another model — the whole
    reason the slug is env config and not code."""
    monkeypatch.setenv("NEUROGENESIS_LLM_MODEL", "vendor/alternate-model")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["body"]["model"] == "vendor/alternate-model"


@pytest.mark.parametrize("value", ["on", "off"])
def test_nemotron_failover_keeps_zdr(llm_env, monkeypatch, value):
    monkeypatch.setenv("NEUROGENESIS_LLM_ZDR", value)
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["body"]["provider"] == {"zdr": True, "data_collection": "deny", "only": ["coreweave", "deepinfra"], "order": ["coreweave", "deepinfra"], "allow_fallbacks": True}


def test_invalid_zdr_refuses_to_build(llm_env, monkeypatch):
    monkeypatch.setenv("NEUROGENESIS_LLM_ZDR", "onn")
    with pytest.raises(ValueError, match="NEUROGENESIS_LLM_ZDR"):
        build_llm()


def test_other_endpoint_keeps_compatible_options(llm_env, monkeypatch):
    monkeypatch.setenv(ENDPOINT, "https://gateway.example/v1")
    calls = _capture_post(monkeypatch, {"choices": [{"message": {"content": "x"}}]})
    build_llm()("p")
    assert calls[0]["body"]["reasoning_effort"] == "high"
    assert "provider" not in calls[0]["body"]
    assert "reasoning" not in calls[0]["body"]
