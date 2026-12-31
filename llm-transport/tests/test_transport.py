"""The shared transport. Every case here is one a caller previously got wrong, or would have."""
import io
import json
import urllib.error

import pytest

from cognition.llm_transport import (MAX_RETRIES, RETRYABLE_STATUS, Deadline, DeadlineExceeded,
                                     TransportError, auth_header, backoff_delay, is_https,
                                     normalize_endpoint, post_json, provider_error_reason,
                                     resolve_retries, resolve_timeout, retrying,
                                     set_telemetry_hooks)


@pytest.mark.parametrize("configured", [
    "https://res.openai.azure.com",
    "https://res.openai.azure.com/",
    "https://res.openai.azure.com/openai",
    "https://res.openai.azure.com/openai/v1",              # what the Foundry portal SHOWS
    "https://res.openai.azure.com/openai/v1/",
    "https://res.openai.azure.com/openai/v1/responses",
    "https://res.openai.azure.com/openai/v1/chat/completions",
    "https://res.openai.azure.com/OpenAI/V1",              # case-insensitive
    "  https://res.openai.azure.com/openai/v1  ",          # stray whitespace from a paste
])
def test_route_suffixes_normalize_to_the_resource_base(configured):
    assert normalize_endpoint(configured) == "https://res.openai.azure.com"


def test_unrecognized_path_is_preserved():
    """A path we don't recognize is far more likely a real gateway route than a mispaste, so
    normalization is a suffix whitelist — truncating it would break a working config."""
    assert normalize_endpoint("https://gw.example/azure-openai-proxy") == \
        "https://gw.example/azure-openai-proxy"


# The three cases this module LACKED while `ng_engine.llm` had them. They arrived here by moving
# that caller's normalizer in rather than trimming it to fit — the drift ran in the direction
# nobody was checking, so the weaker copy was the shared one and the synthesizer inherited it.

def test_an_already_doubled_paste_is_stripped_repeatedly():
    """One pass leaves ".../openai/v1", which then doubles again into a 404. An operator who pasted
    once, saw it fail, and pasted the "fixed" value is exactly how this shape arises."""
    assert normalize_endpoint("https://res.openai.azure.com/openai/v1/openai/v1") == \
        "https://res.openai.azure.com"
    assert normalize_endpoint(
        "https://res.openai.azure.com/openai/v1/openai/v1/chat/completions") == \
        "https://res.openai.azure.com"


@pytest.mark.parametrize("configured", [
    "https://res.openai.azure.com/openai/v1?api-version=2024-10-21",
    "https://res.openai.azure.com?api-version=2024-10-21",
    "https://res.openai.azure.com/openai/v1#frag",
])
def test_a_query_or_fragment_is_dropped(configured):
    """Appending a path to a query string yields "...?api-version=2024-10-21/openai/v1/chat/
    completions" — not so much a 404 as nonsense. The classic route always carries one."""
    assert normalize_endpoint(configured) == "https://res.openai.azure.com"


def test_the_classic_deployments_route_is_cut():
    """The pre-v1 surface a resource's "target URI" and sample code still show. The deployment name
    sits MID-path, so it cannot be matched as a suffix — it is found as a segment and everything
    from it is dropped."""
    assert normalize_endpoint(
        "https://res.openai.azure.com/openai/deployments/sample-model/chat/completions"
        "?api-version=2024-10-21") == "https://res.openai.azure.com"


def test_a_route_only_value_normalizes_to_nothing_rather_than_guessing():
    """No scheme, no host — there is nothing to recover, and inventing one would be worse than
    reporting it. Callers turn this into their own "you pasted only a route" message."""
    assert normalize_endpoint("/openai/v1") == ""


@pytest.mark.parametrize("endpoint,expected", [
    ("https://res.openai.azure.com", True),
    ("HTTPS://res.openai.azure.com", True),
    ("http://res.openai.azure.com", False),
    ("res.openai.azure.com", False),
    ("", False),
])
def test_is_https(endpoint, expected):
    assert is_https(endpoint) is expected


def test_auth_header_modes_carry_one_credential_each():
    """`api-key` is checked by Azure OpenAI itself; `Authorization` by an OpenAI-compatible
    gateway. A request carries one credential, for one validator — never both."""
    assert auth_header("k", mode="azure")["api-key"] == "k"
    assert auth_header("k")["Content-Type"] == "application/json"
    assert "Authorization" not in auth_header("k", mode="azure")
    assert "api-key" not in auth_header("k", mode="bearer")


def test_bearer_mode_sends_the_scheme_not_the_bare_key():
    """`bearer` is the mode all three cognition callers use (OpenRouter and every other
    OpenAI-compatible gateway). Unlike the Azure modes the credential is SCHEME + token, so a
    bare key here is a 401 -- and it was this test's stand-in for "unknown mode" until the
    provider move made it real."""
    assert auth_header("k", mode="bearer")["Authorization"] == "Bearer k"
    assert auth_header("k", mode="bearer")["Content-Type"] == "application/json"
    assert "api-key" not in auth_header("k", mode="bearer")


def test_unknown_auth_mode_raises():
    """A silently wrong header is a 401 at request time, far from its cause."""
    with pytest.raises(ValueError, match="unknown auth mode"):
        auth_header("k", mode="gateway-guess")


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_unset_timeout_is_the_default(raw):
    assert resolve_timeout(raw) == 30.0


@pytest.mark.parametrize("raw", ["0", "-5", "not-a-number", "inf", "-inf", "nan"])
def test_nonsense_timeout_falls_back_and_warns(raw):
    """0/negative reaches urlopen and fails EVERY call — for a layer that degrades on failure,
    that is silent total loss with one warning to show for it. `inf` and `nan` fail the same way
    one layer down (`socket.settimeout` raises), and `inf` reads like "no timeout" to an operator."""
    warnings = []
    assert resolve_timeout(raw, warn=warnings.append) == 30.0
    assert len(warnings) == 1


def test_valid_timeout_is_used():
    assert resolve_timeout("60") == 60.0


@pytest.mark.parametrize("raw", [None, "", "0", "inf", "not-a-number"])
def test_a_none_default_means_no_timeout(raw):
    """The ng-engine prose layer's shape: unset or nonsense sends no timeout at all."""
    assert resolve_timeout(raw, default=None, warn=lambda m: None) is None


def test_a_non_finite_timeout_would_fail_every_call_at_urlopen():
    """Why `inf` is nonsense rather than "no timeout": it raises before a byte is sent. Pins the
    platform behavior the resolver guards against, so the guard's reason stays checkable."""
    import socket
    with socket.socket() as sock, pytest.raises(OverflowError):
        sock.settimeout(float("inf"))


def test_post_json_wraps_transport_failure_with_the_label_and_url():
    """Raises rather than returning a sentinel: callers disagree on what to do (degrade to
    extractive prose vs. hand it to a fallback ladder), and collapsing "broke" into "returned
    nothing" takes that choice away from both."""
    with pytest.raises(RuntimeError, match=r"my-label call to 'http://127\.0\.0\.1:1/x' failed"):
        post_json("http://127.0.0.1:1/x", {}, {"Content-Type": "application/json"}, 0.5,
                  label="my-label")


def test_a_connection_failure_is_a_retryable_transport_error():
    """`TransportError` subclasses RuntimeError, so nothing that already caught RuntimeError
    changes — `retryable` is additive information about the SAME failure."""
    with pytest.raises(TransportError) as excinfo:
        post_json("http://127.0.0.1:1/x", {}, {}, 0.5)
    assert isinstance(excinfo.value, RuntimeError)
    assert excinfo.value.retryable and excinfo.value.status is None


def test_model_call_injects_only_traceparent_and_observes_the_network(monkeypatch):
    seen = {}
    entered = []

    class _Span:
        def __enter__(self):
            entered.append("enter")

        def __exit__(self, *args):
            entered.append("exit")

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def urlopen(request, **kwargs):
        seen.update(dict(request.header_items()))
        return _Resp(b'{"ok": true}')

    monkeypatch.setattr("cognition.llm_transport.transport._open_request", urlopen)
    traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    set_telemetry_hooks(lambda: traceparent, lambda _label: _Span())
    try:
        assert post_json("http://127.0.0.1/model", {}, {"Authorization": "Bearer secret"},
                         1.0, local_only=True) == {"ok": True}
    finally:
        set_telemetry_hooks(None, None)
    assert seen["Traceparent"] == traceparent
    assert "Baggage" not in seen
    assert entered == ["enter", "exit"]


def test_post_json_passes_no_timeout_through_to_urlopen(monkeypatch):
    """`timeout=None` is the ng-engine prose layer's default: it must reach `urlopen`
    as None -- block until answered -- not be replaced by a transport default."""
    seen = {}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def urlopen(request, **kwargs):
        seen.update(kwargs)
        return _Resp(b'{"ok": true}')

    monkeypatch.setattr("cognition.llm_transport.transport._open_request", urlopen)
    assert post_json("http://127.0.0.1/model", {}, {}, None, local_only=True) == {"ok": True}
    assert "timeout" in seen and seen["timeout"] is None


# ------------------------------------------------------------------- retry classification

def _http_error(status, *, headers=None):
    return urllib.error.HTTPError("https://gw/x", status, "boom", headers or {}, io.BytesIO(b""))


def _raising(*errors):
    """A call that raises each of `errors` in turn, then returns a success payload."""
    calls = {"n": 0}

    def call():
        i = calls["n"]
        calls["n"] += 1
        if i < len(errors):
            raise errors[i]
        return {"ok": calls["n"]}

    return call, calls


@pytest.mark.parametrize("status", sorted(RETRYABLE_STATUS))
def test_gateway_and_backend_statuses_are_retryable(status, monkeypatch):
    """429 is gateway throttling, 5xx the backend, 408/425 the request never landing — all of them the
    server saying "later", none of them a reason to give up a whole turn's synthesis."""
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **kw: (_ for _ in ()).throw(
        _http_error(status)))
    with pytest.raises(TransportError) as excinfo:
        post_json("https://gw/x", {}, {}, 1.0)
    assert excinfo.value.retryable and excinfo.value.status == status


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_request_and_credential_statuses_are_not_retryable(status, monkeypatch):
    """A malformed request or a bad key fails identically on every attempt, so retrying it only
    multiplies the timeout — these are deploy errors, and the caller should hear about them now."""
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **kw: (_ for _ in ()).throw(
        _http_error(status)))
    with pytest.raises(TransportError) as excinfo:
        post_json("https://gw/x", {}, {}, 1.0)
    assert not excinfo.value.retryable and excinfo.value.status == status


def test_a_non_json_body_is_not_retryable(monkeypatch):
    """The call SUCCEEDED and the body was not JSON — a deterministic property of that response, so
    a second identical request earns a second identical parse error."""
    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **kw: _Resp(b"<html>nope</html>"))
    with pytest.raises(TransportError) as excinfo:
        post_json("https://gw/x", {}, {}, 1.0)
    assert not excinfo.value.retryable


def test_retry_after_is_obeyed_over_our_own_backoff(monkeypatch):
    """A quota window is a fact we cannot compute; guessing shorter just spends another attempt
    earning the same 429."""
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **kw: (_ for _ in ()).throw(
        _http_error(429, headers={"Retry-After": "7"})))
    with pytest.raises(TransportError) as excinfo:
        post_json("https://gw/x", {}, {}, 1.0)
    assert excinfo.value.retry_after == 7.0
    assert backoff_delay(0, excinfo.value) == 7.0


@pytest.mark.parametrize("raw,expected", [("3600", 60.0), ("0", None), ("-1", None),
                                          ("Wed, 21 Oct 2026 07:28:00 GMT", None)])
def test_unusable_retry_after_values_fall_back_to_backoff(raw, expected, monkeypatch):
    """Capped because a header can say "an hour" and these callers run inside a job with a timeout;
    the HTTP-date form is ignored rather than parsed, since a wrong parse beats no default."""
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **kw: (_ for _ in ()).throw(
        _http_error(503, headers={"Retry-After": raw})))
    with pytest.raises(TransportError) as excinfo:
        post_json("https://gw/x", {}, {}, 1.0)
    assert excinfo.value.retry_after == expected


# ------------------------------------------------------------------- the provider's own reason
#
# Synthetic error response with an echoed prompt that must never reach clients.
_OVERFLOW_BODY = (b'{"error":{"message":"This endpoint\'s maximum context length is 4096 tokens.'
                  b'\\n       However, you requested about 5120 tokens (5120 of text input).",'
                  b'"code":400,"metadata":{"provider_name":null,"raw":"ECHOED-PROMPT-TEXT"}}}')


def _http_error_with_body(status, body):
    return urllib.error.HTTPError("https://gw/x", status, "Bad Request", {}, io.BytesIO(body))


def _post_failing_with(monkeypatch, error):
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **kw: (_ for _ in ()).throw(error))
    with pytest.raises(TransportError) as excinfo:
        post_json("https://gw/x", {}, {}, 1.0)
    return excinfo.value


def test_an_openrouter_error_body_puts_its_reason_on_the_error(monkeypatch):
    err = _post_failing_with(monkeypatch, _http_error_with_body(400, _OVERFLOW_BODY))
    reason = ("This endpoint's maximum context length is 4096 tokens. However, you requested "
              "about 5120 tokens (5120 of text input).")
    assert err.provider_message == reason
    assert "HTTP Error 400" in str(err) and err.status == 400 and not err.retryable


_CREDITS_BODY = (b'{"error":{"message":"This request requires more credits, or fewer max_tokens. '
                 b'You requested up to 32768 tokens, but can only afford 1200. To increase, visit '
                 b'https://openrouter.ai/settings/credits","code":402}}')


def test_the_providers_reason_never_joins_the_message(monkeypatch):
    """Exclude account details from client-facing exception messages."""
    err = _post_failing_with(monkeypatch, _http_error_with_body(402, _CREDITS_BODY))
    assert "can only afford" in err.provider_message
    assert "afford" not in str(err) and "settings/credits" not in str(err)
    assert str(err) == "chat/completions call to 'https://gw/x' failed: HTTP Error 402: Bad Request"


def test_a_named_upstream_provider_is_kept_beside_the_generic_message(monkeypatch):
    """Upstream of OpenRouter the message is usually just "Provider returned error"; the name is
    what tells a CoreWeave rejection from OpenRouter's own refusal. `raw` stays unread."""
    body = json.dumps({"error": {"message": "Provider returned error", "code": 502, "metadata": {
        "provider_name": "CoreWeave", "raw": "ECHOED-PROMPT-TEXT"}}}).encode()
    err = _post_failing_with(monkeypatch, _http_error_with_body(502, body))
    assert err.provider_message == "Provider returned error (provider CoreWeave)"


def test_the_shared_extractor_reads_an_in_band_error_body_the_same_way():
    assert provider_error_reason(json.loads(_OVERFLOW_BODY)).startswith(
        "This endpoint's maximum context length")
    assert provider_error_reason({"error": "plain string reason"}) == "plain string reason"
    for payload in ({"choices": []}, {"error": {"code": 1}}, None, "text", {"error": {"message": " "}}):
        assert provider_error_reason(payload) is None


def test_the_reason_is_one_bounded_line_without_control_characters(monkeypatch):
    long_message = "first line\n\tsecond line \x1b[31mred\x1b[0m " + "x" * 1000
    body = json.dumps({"error": {"message": long_message}}).encode()
    err = _post_failing_with(monkeypatch, _http_error_with_body(502, body))
    assert "\n" not in err.provider_message and "\t" not in err.provider_message
    assert "\x1b" not in err.provider_message
    assert len(err.provider_message) <= 300 and err.provider_message.endswith("…")
    assert err.provider_message.startswith("first line second line [31mred[0m")


def test_metadata_raw_never_reaches_the_error(monkeypatch):
    err = _post_failing_with(monkeypatch, _http_error_with_body(400, _OVERFLOW_BODY))
    assert "ECHOED-PROMPT-TEXT" not in str(err)
    assert "ECHOED-PROMPT-TEXT" not in err.provider_message


@pytest.mark.parametrize("body", [
    b"<html><body>502 Bad Gateway</body></html>",         # a proxy's page, not the provider's
    b'{"error":{"code":400}}',                             # no message to report
    b'{"detail":"not the OpenAI/OpenRouter shape"}',
    b"",
])
def test_a_body_without_a_provider_reason_falls_back_to_the_old_message(body, monkeypatch):
    err = _post_failing_with(monkeypatch, _http_error_with_body(400, body))
    assert err.provider_message is None
    assert str(err) == "chat/completions call to 'https://gw/x' failed: HTTP Error 400: Bad Request"


def test_a_verbose_error_body_is_still_read(monkeypatch):
    """The bodies that carry the most detail are the long ones: `metadata.raw` can echo a whole
    request. A few KB of it must not cost the reason in front of it."""
    body = json.dumps({"error": {"message": "the real reason", "metadata": {
        "raw": "r" * 20_000}}}).encode()
    err = _post_failing_with(monkeypatch, _http_error_with_body(400, body))
    assert err.provider_message == "the real reason"


def test_an_oversized_error_body_falls_back_rather_than_parsing_a_prefix(monkeypatch):
    body = ('{"error":{"message":"%s"}}' % ("y" * 70_000)).encode()
    err = _post_failing_with(monkeypatch, _http_error_with_body(400, body))
    assert err.provider_message is None
    assert str(err).endswith("failed: HTTP Error 400: Bad Request")


def test_a_parse_failure_that_is_not_a_value_error_still_raises_the_transport_error(monkeypatch):
    """Reading the body is diagnostics, so no failure in it may change which exception the call
    raises. The parse is the live risk: `RecursionError` on a deeply nested body is a
    `RuntimeError`, caught neither by a `ValueError` clause here nor by `post_json`'s own, so it
    would reach the caller in place of the `TransportError` carrying this failure's status,
    retryability and `Retry-After`. Injected rather than provoked with `[[[[...`, because which
    bodies raise it is an interpreter-version fact (3.14's json parser is iterative) and the
    handler must hold either way."""
    def _boom(_raw):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(json, "loads", _boom)
    err = _post_failing_with(monkeypatch, _http_error_with_body(503, _OVERFLOW_BODY))
    assert err.provider_message is None
    assert err.status == 503 and err.retryable


def test_a_call_without_a_timeout_never_reads_the_error_body(monkeypatch):
    """The body read is a socket read bounded only by the call's timeout. With none, a provider
    that stalls its error body would hang a call that used to fail at once."""
    reads = []

    class _Body(io.BytesIO):
        def read(self, *args):
            reads.append(args)
            return super().read(*args)

    error = urllib.error.HTTPError("https://gw/x", 400, "Bad Request", {}, _Body(_OVERFLOW_BODY))
    monkeypatch.setattr("cognition.llm_transport.transport._open_request", lambda *a, **kw: (_ for _ in ()).throw(error))
    with pytest.raises(TransportError) as excinfo:
        post_json("https://gw/x", {}, {}, None)
    assert reads == [] and excinfo.value.provider_message is None
    assert excinfo.value.status == 400


def test_the_model_span_records_the_http_status(monkeypatch):
    """App Insights showed the OTel status (`ResultCode 2`) for both a 400 and a 429, so the span
    alone could not tell a guaranteed failure from throttling."""
    recorded = {}

    class _Span:
        def set_attribute(self, key, value):
            recorded[key] = value

    class _Observed:
        def __enter__(self):
            return _Span()

        def __exit__(self, *args):
            return False

    set_telemetry_hooks(None, lambda _label: _Observed())
    try:
        _post_failing_with(monkeypatch, _http_error_with_body(429, b""))
    finally:
        set_telemetry_hooks(None, None)
    assert recorded == {"http.response.status_code": 429}


def test_backoff_grows_and_is_jittered():
    """Equal jitter — half fixed, half random — so several workers throttled by one gateway do not
    march back in lockstep and re-throttle each other."""
    for attempt, ceiling in [(0, 1.0), (1, 2.0), (2, 4.0), (9, 8.0)]:   # 9 hits the cap
        delays = {backoff_delay(attempt) for _ in range(20)}
        assert all(ceiling / 2 <= d <= ceiling for d in delays)
        assert len(delays) > 1, "identical delays across draws — the jitter is not jittering"


# ------------------------------------------------------------------- retrying()

def test_retrying_rides_out_a_transient_failure():
    call, calls = _raising(TransportError("429", status=429, retryable=True))
    slept = []
    assert retrying(call, retries=2, sleep=slept.append) == {"ok": 2}
    assert calls["n"] == 2 and len(slept) == 1


def test_retrying_gives_up_after_the_budget_and_reraises_the_last_failure():
    err = TransportError("still 503", status=503, retryable=True)
    call, calls = _raising(err, err, err, err)
    with pytest.raises(TransportError, match="still 503"):
        retrying(call, retries=2, sleep=lambda _d: None)
    assert calls["n"] == 3, "retries=2 means 3 attempts total, not 2 and not 4"


def test_retrying_does_not_retry_a_terminal_failure():
    call, calls = _raising(TransportError("401", status=401, retryable=False))
    with pytest.raises(TransportError):
        retrying(call, retries=5, sleep=lambda _d: None)
    assert calls["n"] == 1


def test_retrying_does_not_retry_a_plain_runtime_error():
    """An injected transport (or any caller-side failure) raising a bare RuntimeError asserts "the
    call broke" and makes no claim that trying again would help — so it surfaces on the first go."""
    call, calls = _raising(RuntimeError("stub says no"))
    with pytest.raises(RuntimeError, match="stub says no"):
        retrying(call, retries=5, sleep=lambda _d: None)
    assert calls["n"] == 1


def test_retrying_defaults_to_a_single_attempt():
    """`post_json`'s worst-case latency must not change for a caller that never asked for retries."""
    call, calls = _raising(TransportError("503", status=503, retryable=True))
    with pytest.raises(TransportError):
        retrying(call, sleep=lambda _d: None)
    assert calls["n"] == 1


def test_retrying_reports_each_retry():
    warnings = []
    err = TransportError("503", status=503, retryable=True)
    call, _ = _raising(err, err)
    retrying(call, retries=2, sleep=lambda _d: None, warn=warnings.append, label="synth")
    assert len(warnings) == 2 and all("synth" in w and "retry" in w for w in warnings)


# ------------------------------------------------------------------- Deadline

class _Clock:
    """A monotonic clock a test moves by hand; `sleep` advances it, so a backoff costs no wall time."""

    def __init__(self, now=1000.0):
        self.now = now
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_attempt_timeout_is_the_ceiling_capped_at_what_remains():
    clock = _Clock()
    deadline = Deadline.after(55, clock=clock)
    assert deadline.attempt_timeout(30.0) == 30.0
    clock.now += 31
    assert deadline.attempt_timeout(30.0) == pytest.approx(24.0)
    assert deadline.attempt_timeout(None) == pytest.approx(24.0), "no ceiling gets the remainder"


@pytest.mark.parametrize("spent, floor", [(55, 0.0), (60, 0.0), (52, 5.0)])
def test_attempt_timeout_refuses_an_attempt_the_deadline_cannot_hold(spent, floor):
    """Spent, overspent, or under the caller's floor: no attempt starts, and the refusal is a
    non-retryable `TransportError`, so `retrying` passes it straight up."""
    clock = _Clock()
    deadline = Deadline.after(55, clock=clock, min_attempt=floor)
    clock.now += spent
    with pytest.raises(DeadlineExceeded) as raised:
        deadline.attempt_timeout(30.0)
    assert isinstance(raised.value, TransportError) and not raised.value.retryable


def test_retrying_does_not_sleep_past_its_deadline():
    """The overrun this closes: ng-engine's hand-rolled budget capped each attempt, but `retrying`
    knew nothing of it and slept regardless, so the deadline was only noticed AFTER the sleep."""
    clock = _Clock()
    deadline = Deadline.after(10, clock=clock, min_attempt=5.0)
    err = TransportError("504", status=504, retryable=True, provider_message="upstream timed out")

    def call():
        clock.now += 6                       # each attempt eats 6 s, then times out
        raise err

    with pytest.raises(DeadlineExceeded) as raised:
        retrying(call, retries=2, sleep=clock.sleep, deadline=deadline)
    assert clock.slept == [], "a backoff that leaves under the floor must not be slept"
    assert clock.now == 1006, "one attempt, then the loop stopped"
    # The failure it ends stays readable: chained, with the status and the operator's reason.
    assert raised.value.__cause__ is err
    assert raised.value.status == 504 and raised.value.provider_message == "upstream timed out"


def test_a_retry_after_longer_than_the_time_left_gives_up_at_once():
    clock = _Clock()
    deadline = Deadline.after(30, clock=clock)
    call, calls = _raising(TransportError("429", status=429, retryable=True, retry_after=45.0))
    with pytest.raises(DeadlineExceeded):
        retrying(call, retries=2, sleep=clock.sleep, deadline=deadline)
    assert calls["n"] == 1 and clock.slept == []


def test_a_deadline_with_room_changes_nothing():
    clock = _Clock()
    deadline = Deadline.after(600, clock=clock)
    call, calls = _raising(TransportError("503", status=503, retryable=True))
    assert retrying(call, retries=2, sleep=clock.sleep, deadline=deadline) == {"ok": 2}
    assert calls["n"] == 2 and len(clock.slept) == 1


# ------------------------------------------------------------------- resolve_retries

@pytest.mark.parametrize("raw", [None, "", "   "])
def test_unset_retries_is_the_default(raw):
    assert resolve_retries(raw) == 0
    assert resolve_retries(raw, default=2) == 2


@pytest.mark.parametrize("raw", ["-1", "not-a-number", "2.5"])
def test_nonsense_retries_falls_back_and_warns(raw):
    warnings = []
    assert resolve_retries(raw, default=2, warn=warnings.append) == 2
    assert len(warnings) == 1


def test_retries_are_capped():
    """Every extra attempt costs a full timeout plus a backoff, inside a job that has to finish."""
    warnings = []
    assert resolve_retries("99", warn=warnings.append) == MAX_RETRIES
    assert len(warnings) == 1


def test_model_span_names_the_provider_that_was_asked_and_the_one_that_answered(monkeypatch):
    """a trace says which provider served (or throttled) each attempt, on a closed
    vocabulary rather than the response's free text."""
    attributes = []

    class _Span:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def set_attribute(self, key, value):
            attributes.append((key, value))

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    answers = iter([b'{"provider": "Io Net", "choices": []}', b'{"provider": "Something New"}'])
    monkeypatch.setattr("cognition.llm_transport.transport._open_request",
                        lambda request, **kwargs: _Resp(next(answers)))
    set_telemetry_hooks(None, lambda _label: _Span())
    try:
        post_json("http://127.0.0.1/model", {"provider": {"only": ["deepinfra"]}}, {}, 1.0, local_only=True)
        post_json("http://127.0.0.1/model", {"provider": {"only": ["coreweave", "deepinfra"]}}, {}, 1.0,
                  local_only=True)
    finally:
        set_telemetry_hooks(None, None)
    # Pinned: the asked provider first, then the answering one; unpinned: only the answer's.
    assert attributes == [("cognition.model.provider", "deepinfra"), ("cognition.model.provider", "io-net"),
                          ("cognition.model.provider", "other")]
