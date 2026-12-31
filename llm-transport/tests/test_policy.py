"""OpenRouter routing restrictions must not leak to other compatible gateways."""
import pytest
from cognition.llm_transport import chat_policy, resolve_zdr, takes_reasoning


@pytest.mark.parametrize('endpoint', ['https://openrouter.ai/api/v1', 'https://api.openrouter.ai/v1'])
def test_openrouter_defaults(endpoint):
    assert chat_policy(endpoint, 'none') == {
        'provider': {'zdr': True}, 'reasoning': {'enabled': False}}
    assert chat_policy(endpoint, 'omit', zdr=False) == {'provider': {'zdr': False}}
    assert chat_policy(endpoint, 'low')['reasoning'] == {'effort': 'low'}


@pytest.mark.parametrize('endpoint', ['https://gateway.example/v1', 'https://openrouter.ai.example/v1'])
def test_other_gateways(endpoint):
    assert chat_policy(endpoint, 'none') == {'reasoning_effort': 'none'}
    assert chat_policy(endpoint, 'omit') == {}
    assert chat_policy(endpoint, 'high', model='nvidia/nemotron-3.5-lightning') == {
        'reasoning_effort': 'high'}


@pytest.mark.parametrize('effort, reasoning', [
    ('none', {'enabled': False}), ('high', {'effort': 'high'}), ('omit', None)])
@pytest.mark.parametrize('zdr', [True, False])
def test_nemotron_private_failover_cannot_disable_privacy(effort, reasoning, zdr):
    policy = chat_policy('https://openrouter.ai/api/v1', effort,
                         model='nvidia/nemotron-3.5-lightning', zdr=zdr)
    assert policy['provider'] == {
        'zdr': True, 'data_collection': 'deny', 'only': ['coreweave', 'deepinfra'],
        'order': ['coreweave', 'deepinfra'], 'allow_fallbacks': True}
    assert policy.get('reasoning') == reasoning


def test_other_models_are_not_restricted_to_coreweave():
    assert chat_policy('https://openrouter.ai/api/v1', 'high', model='qwen/qwen3.7-flash') == {
        'provider': {'zdr': True}, 'reasoning': {'effort': 'high'}}


@pytest.mark.parametrize('effort', ['none', 'high', 'omit'])
@pytest.mark.parametrize('model', ['scaledown/summarize', 'ScaleDown/extract'])
@pytest.mark.parametrize('zdr', [True, False])
def test_scaledown_takes_no_reasoning_field_and_cannot_disable_privacy(effort, model, zdr):
    """ScaleDown's OpenRouter models accept max_tokens alone; whatever effort a caller is
    configured with, none is sent, and ZDR with data collection denied always is."""
    assert not takes_reasoning(model)
    assert chat_policy('https://openrouter.ai/api/v1', effort, model=model, zdr=zdr) == {
        'provider': {'zdr': True, 'data_collection': 'deny'}}


@pytest.mark.parametrize('model', ['nvidia/nemotron-3.5-lightning', 'qwen/qwen3.7-flash', ''])
def test_other_models_take_reasoning(model):
    assert takes_reasoning(model)


def test_invalid_zdr_is_never_silently_disabled():
    with pytest.raises(ValueError, match='MY_ZDR'):
        resolve_zdr('onn', setting='MY_ZDR')
    assert resolve_zdr(False) is False
    assert resolve_zdr('') is True


def test_empty_private_allowlist_is_refused():
    from cognition.llm_transport.policy import private_provider_failover
    with pytest.raises(ValueError, match="allowlist"):
        private_provider_failover([])


POLICY = {"zdr": True, "data_collection": "deny", "only": ["coreweave", "deepinfra"],
          "order": ["coreweave", "deepinfra"], "allow_fallbacks": True,
          "require_parameters": True}
PINNED = {**POLICY, "only": ["coreweave"], "order": ["coreweave"], "allow_fallbacks": False}


def _post(*outcomes):
    """A stub transport answering each call with the next outcome (an exception is raised)."""
    sent = []

    def post(url, body, headers, timeout):
        sent.append(body.get("provider"))
        outcome = outcomes[len(sent) - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome
    return post, sent


def _send(post, budget=20.0, clock=None, last_resort=()):
    from cognition.llm_transport import primary_first
    slept, warned = [], []
    now = [0.0]

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds
    result = primary_first(post, "u", {"model": "m", "provider": dict(POLICY)}, {}, 30,
                           budget_s=budget, sleep=sleep, clock=clock or (lambda: now[0]),
                           rng=lambda: 0.5, warn=warned.append, last_resort=last_resort)
    return result, slept, warned


def test_primary_first_pins_the_first_provider_and_keeps_privacy():
    post, sent = _post({"ok": 1})
    assert _send(post)[0] == {"ok": 1}
    assert sent == [PINNED]


def test_primary_first_retries_429s_on_the_primary_then_succeeds():
    from cognition.llm_transport import TransportError
    throttled = TransportError("429", status=429, retryable=True)
    post, sent = _post(throttled, throttled, {"ok": 1})
    result, slept, warned = _send(post)
    assert result == {"ok": 1} and sent == [PINNED] * 3
    assert slept == [0.5, 1.0] and not warned


def test_primary_first_fails_over_once_the_budget_is_spent():
    from cognition.llm_transport import TransportError
    throttled = TransportError("429", status=429, retryable=True)
    post, sent = _post(throttled, throttled, throttled, {"ok": 2})
    result, slept, warned = _send(post, budget=2.0)
    assert result == {"ok": 2}
    assert sent == [PINNED, PINNED, PINNED, POLICY]  # 0.5 + 1.0 slept; another 2.0 would not fit
    assert len(warned) == 1 and "coreweave" in warned[0]


def test_a_primary_404_or_5xx_sends_the_full_policy_and_its_failure_propagates():
    import pytest
    from cognition.llm_transport import TransportError
    unavailable = TransportError("404 no endpoints", status=404, retryable=False)
    post, sent = _post(unavailable, {"ok": 3})
    assert _send(post)[0] == {"ok": 3} and sent == [PINNED, POLICY]
    post, sent = _post(TransportError("503", status=503, retryable=True),
                       TransportError("502", status=502, retryable=True))
    with pytest.raises(TransportError, match="502"):
        _send(post)
    assert sent == [PINNED, POLICY]


def test_a_timeout_goes_back_to_the_callers_retry_and_never_to_a_slower_provider():
    """A call CoreWeave could not finish in time would run out the same clock on DeepInfra or
    io.net, so a status-less failure is never escalated, from the primary or from the policy."""
    import pytest
    from cognition.llm_transport import TransportError
    post, sent = _post(TransportError("timed out", retryable=True))
    with pytest.raises(TransportError, match="timed out"):
        _send(post, last_resort=("io-net",))
    assert sent == [PINNED]
    post, sent = _post(TransportError("timed out", retryable=True))
    with pytest.raises(TransportError, match="timed out"):
        _send(post, budget=0, last_resort=("io-net",))
    assert sent == [POLICY]


def test_when_the_last_resort_fails_the_failovers_429_is_the_verdict():
    """io.net's own 404 or timeout must not turn "every provider was throttled" into a failure the
    caller would not retry."""
    import pytest
    from cognition.llm_transport import TransportError
    throttled = TransportError("429 throttled", status=429, retryable=True)
    for last in (TransportError("404 io.net", status=404, retryable=False),
                 TransportError("io.net timed out", retryable=True)):
        post, sent = _post(throttled, last)
        with pytest.raises(TransportError) as raised:
            _send(post, budget=0, last_resort=("io-net",))
        assert raised.value is throttled and raised.value.__cause__ is last
        assert sent == [POLICY, IO_NET]


def test_a_deadline_is_never_retried_or_escalated_even_after_a_429():
    import pytest
    from cognition.llm_transport import DeadlineExceeded
    spent = DeadlineExceeded("deadline spent", status=429)
    post, sent = _post(spent)
    with pytest.raises(DeadlineExceeded):
        _send(post, last_resort=("io-net",))
    assert sent == [PINNED]


def test_a_retry_after_is_waited_and_the_primary_is_asked_a_bounded_number_of_times():
    from cognition.llm_transport import TransportError, primary_first
    from cognition.llm_transport.policy import MAX_PRIMARY_ATTEMPTS
    asked = TransportError("429", status=429, retryable=True, retry_after=3.0)
    post, sent = _post(asked, {"ok": 7})
    result, slept, _ = _send(post)
    assert result == {"ok": 7} and slept == [3.0]
    # A sleep that does not wait (an injected test seam) must still end the loop.
    calls = []

    def always_throttled(url, body, headers, timeout):
        calls.append(body["provider"]["only"])
        raise TransportError("429", status=429, retryable=True)
    import pytest
    waits = []
    with pytest.raises(TransportError):
        primary_first(always_throttled, "u", {"provider": dict(POLICY)}, {}, 30, budget_s=20.0,
                      sleep=waits.append, clock=lambda: 0.0)
    assert calls.count(["coreweave"]) == MAX_PRIMARY_ATTEMPTS and calls[-1] == POLICY["only"]
    # A wait only between attempts: none after the last one, before the failover.
    assert len(waits) == MAX_PRIMARY_ATTEMPTS - 1


def test_primary_first_leaves_single_provider_and_disabled_bodies_alone():
    from cognition.llm_transport import primary_first
    for body, budget in (({"provider": {"zdr": True}}, 20.0), ({"provider": dict(POLICY)}, 0),
                         ({}, 20.0)):
        post, sent = _post({"ok": 4})
        assert primary_first(post, "u", body, {}, 30, budget_s=budget) == {"ok": 4}
        assert sent == [body.get("provider")]


def test_a_failure_every_provider_shares_is_not_sent_twice():
    import pytest
    from cognition.llm_transport import TransportError
    post, sent = _post(TransportError("401 bad key", status=401, retryable=False))
    with pytest.raises(TransportError, match="401"):
        _send(post)
    assert sent == [PINNED]


IO_NET = {**POLICY, "only": ["io-net"], "order": ["io-net"], "allow_fallbacks": False}


def test_nemotron_last_resort_is_io_net_on_openrouter_only():
    from cognition.llm_transport import last_resort_providers
    assert last_resort_providers("https://openrouter.ai/api/v1", "nvidia/nemotron-3.5-lightning") == ("io-net",)
    assert last_resort_providers("https://openrouter.ai/api/v1", "qwen/qwen3.7-flash") == ()
    assert last_resort_providers("https://gateway.example/v1", "nvidia/nemotron-3.5-lightning") == ()


def test_io_net_is_asked_only_after_coreweave_and_deepinfra_both_429():
    from cognition.llm_transport import TransportError
    throttled = TransportError("429", status=429, retryable=True)
    # CoreWeave's budget runs out, then the CoreWeave -> DeepInfra failover is throttled too.
    post, sent = _post(throttled, throttled, throttled, throttled, {"ok": 5})
    result, _, warned = _send(post, budget=2.0, last_resort=("io-net",))
    assert result == {"ok": 5}
    assert sent == [PINNED, PINNED, PINNED, POLICY, IO_NET]
    assert any("io-net" in line for line in warned)


def test_io_net_is_not_asked_when_the_failover_answers_or_fails_for_everyone():
    import pytest
    from cognition.llm_transport import TransportError
    post, sent = _post({"ok": 6})
    assert _send(post, budget=0, last_resort=("io-net",))[0] == {"ok": 6} and sent == [POLICY]
    post, sent = _post(TransportError("400 bad request", status=400, retryable=False))
    with pytest.raises(TransportError, match="400"):
        _send(post, budget=0, last_resort=("io-net",))
    assert sent == [POLICY]


def test_without_a_last_resort_a_throttled_failover_propagates():
    import pytest
    from cognition.llm_transport import TransportError
    throttled = TransportError("429", status=429, retryable=True)
    post, sent = _post(throttled)
    with pytest.raises(TransportError, match="429"):
        _send(post, budget=0)
    assert sent == [POLICY]
