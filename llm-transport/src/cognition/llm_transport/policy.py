"""Provider-specific chat options shared by extraction, prose and recall."""
import random
import time
from urllib.parse import urlparse

# Restrict retries to the same model and the configured provider list.
NEMOTRON_PROVIDERS = ("coreweave", "deepinfra")
#: Asked only after the failover above came back throttled or unavailable (`primary_first`), and
#: only by callers whose calls are short enough to finish there: claims extraction, not answers.
NEMOTRON_LAST_RESORT = ("io-net",)
#: Model families whose OpenRouter endpoints take no `reasoning` field. ScaleDown's task models
#: (`scaledown/summarize`, `scaledown/extract`) accept `max_tokens` and nothing else; their
#: sampling is fixed, so a reasoning effort would be a setting that changes nothing.
NO_REASONING_MODELS = ("scaledown/",)


def takes_reasoning(model: str) -> bool:
    """Whether a request for `model` may carry a reasoning setting."""
    return not (model or "").lower().startswith(NO_REASONING_MODELS)


def private_provider_failover(providers) -> dict:
    """Keep remote failover inside an allowlist and require private endpoints on every try."""
    allowed = list(providers)
    if not allowed:
        raise ValueError("private provider failover requires an allowlist")
    return {"order": allowed, "only": list(allowed), "allow_fallbacks": True,
            "zdr": True, "data_collection": "deny"}


def is_openrouter(endpoint: str) -> bool:
    host = urlparse(endpoint).hostname or ""
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def resolve_zdr(value, *, setting: str = "ZDR") -> bool:
    normalized = str(value).strip().lower()
    if normalized in ("", "1", "true", "on", "yes"):
        return True
    if normalized in ("0", "false", "off", "no"):
        return False
    raise ValueError(f"{setting} must be on or off")


def chat_policy(endpoint: str, reasoning_effort: str, *, zdr: bool = True, model: str = "") -> dict:
    """Use OpenRouter native controls; preserve other compatible APIs' request shape."""
    if is_openrouter(endpoint):
        options = {"provider": {"zdr": zdr}}
        # Prefer CoreWeave, then private same-model capacity. An explicit only-list prevents
        # failover from escaping to other providers; privacy cannot be disabled for this pool.
        if model.lower().startswith("nvidia/nemotron-"):
            options["provider"] = private_provider_failover(NEMOTRON_PROVIDERS)
        if not takes_reasoning(model):
            # Task-specific models always request zero data retention.
            options["provider"] = {"zdr": True, "data_collection": "deny"}
            return options
        if reasoning_effort == "none":
            options["reasoning"] = {"enabled": False}
        elif reasoning_effort != "omit":
            options["reasoning"] = {"effort": reasoning_effort}
        return options
    return {} if reasoning_effort == "omit" else {"reasoning_effort": reasoning_effort}


def last_resort_providers(endpoint: str, model: str) -> tuple:
    """Return the optional final provider for this endpoint and model."""
    if is_openrouter(endpoint) and model.lower().startswith("nvidia/nemotron-"):
        return NEMOTRON_LAST_RESORT
    return ()


def _pinned(body: dict, provider: dict, name: str) -> dict:
    return {**body, "provider": {**provider, "order": [name], "only": [name], "allow_fallbacks": False}}


#: How many times the primary is asked within its budget: the budget is time, and a sleep that does
#: not wait (an injected test clock) must still end the loop.
MAX_PRIMARY_ATTEMPTS = 16


def _escalates(error) -> bool:
    """A failure the next provider in the route might not share, with a status that says so: a
    429, a 404 (the provider no longer serves the model or a required parameter), a 408 or 425, or
    a 5xx. A status-less failure, a socket timeout or a broken connection, is not: a call one
    provider could not finish in time would most likely run out the same clock on a slower one, so
    it goes back to the caller's own `retrying`, which asks the primary again. A `DeadlineExceeded`
    never escalates, whatever status its last attempt carried: the caller has stopped waiting."""
    from .transport import DeadlineExceeded
    if isinstance(error, DeadlineExceeded):
        return False
    status = error.status
    return status in (404, 408, 425, 429) or (status is not None and 500 <= status < 600)


def primary_first(post, url: str, body: dict, headers: dict, timeout, *, budget_s: float,
                  last_resort=(), sleep=time.sleep, clock=time.monotonic, rng=random.random,
                  warn=None) -> dict:
    """Try the primary provider first, preserving every privacy setting.

    Retry throttling within the time and attempt limits. For eligible failures,
    send the original allowlisted policy, followed by at most one explicitly
    configured last resort. Propagate other failures immediately."""
    from .transport import TransportError
    provider = body.get("provider") if isinstance(body, dict) else None
    order = provider.get("order") if isinstance(provider, dict) else None
    if budget_s and budget_s > 0 and isinstance(order, list) and len(order) >= 2:
        pinned = _pinned(body, provider, order[0])
        started, delay, throttled = clock(), 0.5, 0
        for attempt in range(MAX_PRIMARY_ATTEMPTS):
            try:
                return post(url, pinned, headers, timeout)
            except TransportError as error:
                if not _escalates(error):
                    raise
                if error.status != 429:
                    break
                throttled += 1
                wait = max(delay * (0.5 + rng()), getattr(error, "retry_after", None) or 0.0)
                # No wait after the last attempt: the failover goes next, not another try.
                if attempt == MAX_PRIMARY_ATTEMPTS - 1 or clock() - started + wait > budget_s:
                    break
                sleep(wait)
                delay = min(delay * 2, 8.0)
        if warn and throttled:
            warn(f"{order[0]} still throttled after {throttled} attempt(s) -- sending the full "
                 f"provider policy")
    if not last_resort or not isinstance(provider, dict):
        return post(url, body, headers, timeout)
    try:
        return post(url, body, headers, timeout)
    except TransportError as error:
        if not _escalates(error):
            raise
        failover = error
    if warn:
        warn(f"the provider policy could not take the call ({failover.status}) -- last resort: "
             f"{last_resort[0]}")
    try:
        return post(url, _pinned(body, provider, last_resort[0]), headers, timeout)
    except TransportError as last:
        raise failover from last
