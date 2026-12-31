"""HTTP transport for chat completions and structured model requests.

Normalize endpoint paths, select authentication headers, require consent
before remote requests and report bounded error details. Retry budgets
are supplied by callers."""
from __future__ import annotations

import http.client
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from contextlib import nullcontext, contextmanager
from dataclasses import dataclass
from typing import Callable, ContextManager, Dict, Iterator, Optional

from .consent import acknowledgement_required, classify_destination, require_external_model
from .keepalive import open_request as _open_request

_TRACEPARENT_PROVIDER: Optional[Callable[[], Optional[str]]] = None
_MODEL_SPAN_FACTORY: Optional[Callable[[str], ContextManager]] = None
_MODEL_OBSERVER: Optional[Callable[[str, float, str, dict], None]] = None
_EXTERNAL_OBSERVER: Optional[Callable[[str, str], None]] = None


def set_telemetry_hooks(traceparent_provider: Optional[Callable[[], Optional[str]]],
                        model_span_factory: Optional[Callable[[str], ContextManager]],
                        model_observer: Optional[Callable[[str, float, str, dict], None]] = None,
                        external_observer: Optional[Callable[[str, str], None]] = None) -> None:
    """Attach optional runtime telemetry without making this stdlib package depend on OTel."""
    global _TRACEPARENT_PROVIDER, _MODEL_SPAN_FACTORY, _MODEL_OBSERVER, _EXTERNAL_OBSERVER
    _TRACEPARENT_PROVIDER = traceparent_provider
    _MODEL_SPAN_FACTORY = model_span_factory
    _MODEL_OBSERVER = model_observer
    _EXTERNAL_OBSERVER = external_observer


#: OpenRouter's provider names, as its responses spell them, onto a closed vocabulary: a span
#: attribute is never free text from a response.
_PROVIDER_SLUGS = {"coreweave": "coreweave", "deepinfra": "deepinfra", "io net": "io-net",
                   "io-net": "io-net", "ionet": "io-net", "parasail": "parasail"}


def provider_slug(name) -> Optional[str]:
    """`"CoreWeave"` -> `"coreweave"`, `"Io Net"` -> `"io-net"`, an unknown name -> `"other"`."""
    if not isinstance(name, str) or not name.strip():
        return None
    return _PROVIDER_SLUGS.get(name.strip().lower().replace("_", " "), "other")


class _ModelObservation:
    def __init__(self, current_span):
        self.span = current_span
        self.usage = {}
        self.outcome = "incomplete"
        self.serving = None
        self.external_reason = None

    def provider(self, name) -> None:
        """Record a known provider label once per span without interrupting the request."""
        slug = provider_slug(name)
        if slug is None or slug == self.serving or self.span is None:
            return  # a stream names its provider on every chunk; the span needs it once
        self.serving = slug
        try:
            self.span.set_attribute("cognition.model.provider", slug)
        except Exception:
            pass

    def requested(self, body) -> None:
        """A request pinned to one provider names it before any answer, so a refused attempt
        (a 429) still says which provider refused it."""
        provider = body.get("provider") if isinstance(body, dict) else None
        only = provider.get("only") if isinstance(provider, dict) else None
        if isinstance(only, list) and len(only) == 1:
            self.provider(only[0])

    def accept(self, payload):
        if not isinstance(payload, dict):
            return
        self.provider(payload.get("provider"))
        if payload.get("error") is not None:
            self.outcome = "failed"
            error = payload["error"]
            status = error.get("code") if isinstance(error, dict) else None
            self.external_reason = _external_http_reason(status) or "stream_error"
        choices = payload.get("choices")
        if isinstance(choices, list) and any(isinstance(c, dict) and c.get("finish_reason") == "error" for c in choices):
            self.outcome = "failed"
            self.external_reason = "stream_error"
        usage = payload.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        for direction, keys in (("input", ("prompt_tokens", "input_tokens")),
                                ("output", ("completion_tokens", "output_tokens"))):
            value = next((usage[key] for key in keys if key in usage), None)
            if value is None:
                value = payload.get("prompt_eval_count" if direction == "input" else "eval_count")
            if type(value) is int and value >= 0:
                # Streaming usage is a cumulative final report, never a delta per chunk.
                self.usage[direction] = value


def _external_service(url, local_only=False):
    from urllib.parse import urlparse
    if local_only:
        return "local_model"
    host = (urlparse(url).hostname or "").lower()
    if host == "openrouter.ai" or host.endswith(".openrouter.ai"):
        return "openrouter"
    if host == "api.openai.com":
        return "openai"
    if host.endswith((".openai.azure.com", ".services.ai.azure.com", ".inference.ai.azure.com")):
        return "azure_openai"
    return "other_model"


def _external_http_reason(status):
    if type(status) is not int:
        return None
    if status == 429:
        return "http_429"
    if 400 <= status < 500:
        return "http_4xx"
    if 500 <= status < 600:
        return "http_5xx"
    return None


def _external_error_reason(error):
    reason = _external_http_reason(getattr(error, "status", None))
    if reason:
        return reason
    # TransportError wraps urllib/socket failures; inspect classes, never message text.
    cause = error.__cause__ or error
    if isinstance(cause, urllib.error.URLError):
        cause = cause.reason
    if isinstance(cause, TimeoutError):
        return "timeout"
    if isinstance(cause, ValueError):
        return "invalid_response"
    return "transport"


def _external_started(url, local_only):
    if _EXTERNAL_OBSERVER is not None:
        try:
            _EXTERNAL_OBSERVER(_external_service(url, local_only), "started")
        except Exception:
            pass


@contextmanager
def _observe_model(label, url, *, local_only=False):
    started = time.perf_counter()
    observed = _MODEL_SPAN_FACTORY(label) if _MODEL_SPAN_FACTORY else nullcontext()
    with observed as current_span:
        observation = _ModelObservation(current_span)
        try:
            yield observation
        except GeneratorExit:
            if observation.outcome != "failed":
                observation.outcome = "cancelled"
            raise
        except BaseException as error:
            observation.outcome = "failed"
            observation.external_reason = observation.external_reason or _external_error_reason(error)
            raise
        finally:
            if _MODEL_OBSERVER is not None:
                try:
                    _MODEL_OBSERVER(label, time.perf_counter() - started,
                                    observation.outcome, observation.usage)
                except Exception:
                    pass  # Operational export cannot fail the model request.
            if _EXTERNAL_OBSERVER is not None:
                try:
                    _EXTERNAL_OBSERVER(_external_service(url, local_only),
                                       observation.external_reason or observation.outcome)
                except Exception:
                    pass

#: Route suffixes a provider's own UI and docs hand operators, which callers append themselves.
#: Ordered longest-first so the most specific match wins. The bare "/chat/completions" is the
#: OpenRouter-era entry: its documented URL IS base + that operation, so pasting the whole thing
#: into a variable that wants the base is the one paste error left on that path.
_ROUTE_SUFFIXES = ("/openai/v1/chat/completions", "/openai/v1/responses", "/openai/v1", "/openai",
                   "/chat/completions")
#: The CLASSIC (pre-v1) route, which a resource's "target URI" and sample code still show:
#: ".../openai/deployments/<name>/chat/completions". The deployment name sits mid-path, so this
#: one can't be a fixed suffix -- it's matched as a segment and everything from it is dropped.
_CLASSIC_ROUTE = "/openai/deployments/"

DEFAULT_TIMEOUT = 30.0

AUTH_HEADERS = {"azure": "api-key", "bearer": "Authorization"}
#: Modes whose credential is a SCHEME + token rather than the bare key. Kept separate from
#: `AUTH_HEADERS` so a mode that needs no prefix stays a one-line entry.
_AUTH_VALUE_PREFIX = {"bearer": "Bearer "}

# Expiring credentials require a callable, so this mode has no static header.
ENTRA_MODE = "entra"

# Token audience for the public cloud. Other clouds can override this scope.
FOUNDRY_SCOPE = "https://cognitiveservices.azure.com/.default"

#: A callable producing the headers for the NEXT request, asked again every time. The shape a mode
#: whose credential expires needs and a dict cannot be -- see `entra_auth_header`.
HeaderGetter = Callable[[], Dict[str, str]]


def normalize_endpoint(endpoint: str) -> str:
    """Strip query, fragment and known model routes to get the endpoint base.

    Preserve custom path prefixes. The classic deployment route contains
    the deployment name, so strip that route from its first path segment."""
    base = (endpoint or "").strip()
    for mark in ("?", "#"):                      # cut the raw string, not urlunsplit(): urlsplit
        cut = base.find(mark)                    # lowercases the scheme and we preserve it as given
        if cut != -1:
            base = base[:cut]
    base = base.rstrip("/")
    classic = base.lower().find(_CLASSIC_ROUTE)
    if classic != -1:
        base = base[:classic].rstrip("/")
    while True:
        lowered = base.lower()
        for suffix in _ROUTE_SUFFIXES:
            if lowered.endswith(suffix):
                base = base[: -len(suffix)].rstrip("/")
                break
        else:
            return base


def is_https(endpoint: str) -> bool:
    """Whether `endpoint` is https. Callers REFUSE on false rather than downgrading: every auth
    mode here puts the credential in a request header, so a plaintext scheme would put it on the
    wire in cleartext."""
    return (endpoint or "").strip().lower().startswith("https://")


def auth_header(api_key: str, *, mode: str = "azure") -> Dict[str, str]:
    """Build static authorization headers. Expiring tokens need an auth_header_getter."""
    if mode == ENTRA_MODE:
        raise ValueError(
            f"the {ENTRA_MODE!r} auth mode has no static key -- it mints a short-lived Entra token "
            "per request. Use entra_auth_header(), which returns a header getter, or "
            "auth_header_getter(mode) for one shape across every mode.")
    try:
        name = AUTH_HEADERS[mode]
    except KeyError:
        raise ValueError(f"unknown auth mode {mode!r}; known: {sorted(AUTH_HEADERS)}") from None
    return {"Content-Type": "application/json",
            name: f"{_AUTH_VALUE_PREFIX.get(mode, '')}{api_key}"}


def _default_credential(client_id: Optional[str] = None):
    """Load the optional identity SDK when a token is first needed."""
    try:
        from azure.identity import DefaultAzureCredential
    except ImportError as e:              # absent, or a None entry in sys.modules
        raise ModuleNotFoundError(
            f"the {ENTRA_MODE!r} auth mode needs `azure-identity`, which this environment does not "
            "have. Install the optional extra with pip install './llm-transport[azure]'."
        ) from e
    resolved = client_id or os.environ.get("AZURE_CLIENT_ID")
    return DefaultAzureCredential(
        **({"managed_identity_client_id": resolved} if resolved else {}))


def entra_auth_header(*, scope: str = FOUNDRY_SCOPE, client_id: Optional[str] = None,
                      credential_factory: Optional[Callable[[], object]] = None) -> HeaderGetter:
    """Return a callable that asks for a token on every request.

    The credential object is initialized lazily and can cache tokens until expiry.
    Authentication does not grant consent to send data."""
    credential = None

    def headers() -> Dict[str, str]:
        nonlocal credential
        if credential is None:
            credential = (credential_factory or (lambda: _default_credential(client_id)))()
        token = getattr(credential.get_token(scope), "token", None)
        if not token:
            identity = client_id or os.environ.get("AZURE_CLIENT_ID") or "(no AZURE_CLIENT_ID set)"
            raise RuntimeError(
                f"the {ENTRA_MODE!r} auth mode got no token back for {scope!r}. Either this pod is "
                f"not federated to {identity}, or that identity has no data-plane role on the "
                "model resource (Cognitive Services OpenAI User).")
        return {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}

    return headers


def auth_header_getter(mode: str = "azure", api_key: Optional[str] = None, *,
                       scope: str = FOUNDRY_SCOPE, client_id: Optional[str] = None,
                       credential_factory: Optional[Callable[[], object]] = None) -> HeaderGetter:
    """Validate static keys eagerly and return a fresh headers dictionary per request.

    The keyless mode ignores static keys and uses its credential factory instead."""
    if mode == ENTRA_MODE:
        return entra_auth_header(scope=scope, client_id=client_id,
                                 credential_factory=credential_factory)
    if not api_key:                      # falsy, not just None -- see the docstring
        raise ValueError(f"auth mode {mode!r} needs a static key; only {ENTRA_MODE!r} mints its "
                         "own credential")
    headers = auth_header(api_key, mode=mode)
    return lambda: dict(headers)


def resolve_timeout(raw: Optional[str], *, default: Optional[float] = DEFAULT_TIMEOUT,
                    warn=None) -> Optional[float]:
    """Parse a positive finite socket timeout or return the configured default."""
    fallback = "no timeout" if default is None else str(default)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        if warn:
            warn(f"unparseable timeout {raw!r} -- using {fallback}")
        return default
    if not math.isfinite(value) or value <= 0:
        if warn:
            warn(f"timeout must be positive and finite (got {value}) -- using {fallback}")
        return default
    return value


#: The path each auth mode appends to its (normalized) endpoint. NOT cosmetic, and the reason a
#: single "append /chat/completions" was wrong: going DIRECT to an Azure OpenAI resource needs the
#: full `/openai/v1/chat/completions` surface, whereas an OpenAI-compatible gateway wants only
#: the operation. Same model, different paths -- getting this from the auth mode keeps the two from
#: being chosen independently and mismatched, which is a 404 at the first real call.
#: `ENTRA_MODE` shares `azure`'s path because it reaches the SAME direct Azure OpenAI resource:
#: the mode changes who VALIDATES the credential (Entra RBAC rather than the resource key), never
#: where the request goes. Spelled out rather than aliased so every mode's path is readable at the
#: one place they are all listed. A fronted mode with a shorter path is one entry HERE plus one in
#: `AUTH_HEADERS` -- never one alone: `test_route_paths_holds_exactly_the_same_modes_and_nothing_extra`
#: asserts the two key sets agree UP TO the keyless mode -- `set(_ROUTE_PATHS) == set(AUTH_HEADERS)
#: | {ENTRA_MODE}`, since `entra` needs a route but holds no stored key and so cannot appear in
#: `AUTH_HEADERS` at all. This dict is what `chat_completions_url` refuses unknown modes by -- a
#: lookup miss here, re-raised as `ValueError` rather than the `KeyError` it starts as -- so a
#: route added on its own would start routing a mode nothing can authenticate.
_ROUTE_PATHS = {"azure": "/openai/v1/chat/completions", "bearer": "/chat/completions",
                ENTRA_MODE: "/openai/v1/chat/completions"}


def chat_completions_url(endpoint: str, *, mode: str = "azure") -> str:
    """The full chat-completions URL for `endpoint` under `mode`, normalizing the endpoint first
    so a portal-shaped paste (".../openai/v1") cannot double the path."""
    try:
        path = _ROUTE_PATHS[mode]
    except KeyError:
        raise ValueError(f"unknown auth mode {mode!r}; known: {sorted(_ROUTE_PATHS)}") from None
    return f"{normalize_endpoint(endpoint)}{path}"


#: Statuses worth another attempt: the gateway or the model saying "later", not "no". 429 is
#: gateway throttling, 5xx is the backend, 408/425 are the request never landing. Everything else --
#: 400/401/403/404 -- is a malformed request or a bad credential that will fail identically on
#: every attempt, where retrying only multiplies the timeout by the attempt count.
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})

DEFAULT_RETRIES = 0
MAX_RETRIES = 5                #: a floor under "how long can one call block a batch job"
#: Base, cap, and `Retry-After` ceiling carried over from `ng_wpc_p`'s own synthesizer retry
#: loop, which this module absorbed -- same numbers, so folding two implementations into one is not
#: also a silent change to how long a throttled sweep waits.
_BACKOFF_BASE = 1.0
_BACKOFF_CAP = 8.0
_RETRY_AFTER_CAP = 60.0


class TransportError(RuntimeError):
    """A failed chat-completions call, carrying whether it is worth trying again.

    Subclasses `RuntimeError` so every existing `except RuntimeError` / `pytest.raises(RuntimeError)`
    still sees it -- `retryable` is additive information, not a new failure channel.
    """

    def __init__(self, message: str, *, status: Optional[int] = None, retryable: bool = False,
                 retry_after: Optional[float] = None, provider_message: Optional[str] = None):
        super().__init__(message)
        #: HTTP status, when the failure got far enough to have one.
        self.status = status
        self.retryable = retryable
        #: The server's own `Retry-After`, in seconds, when it sent a usable one.
        self.retry_after = retry_after
        # Provider errors can contain account details. Keep them out of str(error).
        self.provider_message = provider_message


class DeadlineExceeded(TransportError):
    """No further attempt fits in the remaining time budget."""

    def __init__(self, message: str, *, status: Optional[int] = None,
                 provider_message: Optional[str] = None):
        super().__init__(message, status=status, retryable=False,
                         provider_message=provider_message)


#: How much of an error body is read looking for the provider's reason. Generous because the
#: bodies that carry the most detail are the long ones: OpenRouter's provider errors carry
#: `metadata.raw`, where some providers echo the request back. Still bounded, and a body larger
#: than this is not parsed at all: a truncated prefix is not JSON, and guessing at one is how a
#: partial string would end up presented as the provider's words.
_ERROR_BODY_LIMIT = 65536
#: The reason goes into an operator's log line: one line, short enough to read there.
_PROVIDER_MESSAGE_LIMIT = 300
#: `metadata.provider_name` names a provider ("CoreWeave"), never a request, so it is safe to keep.
_PROVIDER_NAME_LIMIT = 64


def _one_line(text: str, limit: int) -> Optional[str]:
    """`text` as one printable line cut to `limit`, or None when nothing printable is left."""
    line = "".join(ch for ch in " ".join(text.split()) if ch.isprintable()).strip()
    if not line:
        return None
    return line if len(line) <= limit else line[:limit - 1].rstrip() + "…"


def provider_error_reason(payload) -> Optional[str]:
    """Extract a bounded, single-line message and provider name, if available.

    Ignore raw metadata, which may echo the request. Keep the provider message
    separate from the client-facing exception text."""
    detail = payload.get("error") if isinstance(payload, dict) else None
    message = detail.get("message") if isinstance(detail, dict) else detail
    if not isinstance(message, str):
        return None
    line = _one_line(message, _PROVIDER_MESSAGE_LIMIT)
    if line is None:
        return None
    metadata = detail.get("metadata") if isinstance(detail, dict) else None
    name = metadata.get("provider_name") if isinstance(metadata, dict) else None
    provider = _one_line(name, _PROVIDER_NAME_LIMIT) if isinstance(name, str) else None
    return f"{line} (provider {provider})" if provider else line


def _provider_message(error: BaseException, timeout: Optional[float]) -> Optional[str]:
    """The provider's reason for an HTTP failure, read from its body, or None.

    Reading the body is a socket read, bounded only by the call's own timeout -- `urlopen` leaves
    it on the socket. A call made with NO timeout (`timeout=None` is legal, and the ng-engine
    prose layer makes them when no deadline is configured) therefore skips the read: a provider
    that sent an error status and then stalled its body would otherwise hang a call that used to
    fail at once. Such a call keeps the status-only message it always had.

    A body that is not the expected shape -- a proxy's HTML page, one over `_ERROR_BODY_LIMIT`,
    an unreadable stream -- also returns None.
    """
    if timeout is None:
        return None
    try:
        raw = error.read(_ERROR_BODY_LIMIT + 1)
    except Exception:
        return None
    if not raw or len(raw) > _ERROR_BODY_LIMIT:
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        # Broad like the read above, and for the same reason `_record_status` gives: this body is
        # diagnostics, and a diagnostic must not change which exception the call raises. A parse
        # failure that is not a `ValueError` -- `RecursionError` on a deeply nested body, say, as
        # json raised before its parser became iterative -- would otherwise escape `post_json`'s
        # own `except` too, costing the caller the `TransportError` that carries this failure's
        # status, retryability and `Retry-After`.
        return None
    return provider_error_reason(payload)


def _retry_after_seconds(error: BaseException) -> Optional[float]:
    """The server's `Retry-After` in seconds, when it sent one and it is sane.

    Obeyed over our own backoff because a quota window is a fact we cannot compute -- guessing
    shorter just spends another attempt earning the same 429. Capped anyway: the header can also
    say "an hour", and the callers here run inside a job with a timeout. The HTTP-date form is
    ignored rather than parsed; it is rare from API gateways and a wrong parse is worse than a
    default.
    """
    headers = getattr(error, "headers", None)
    raw = headers.get("Retry-After") if headers is not None else None
    if raw is None:
        return None
    try:
        seconds = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return min(seconds, _RETRY_AFTER_CAP) if seconds > 0 else None


def _classify(error: BaseException, timeout: Optional[float] = None) -> TransportError:
    """Wrap a urllib/decode failure as a `TransportError`, deciding retryability from the status.
    `timeout` is the call's own, and decides whether an HTTP error's body is read at all (see
    `_provider_message`)."""
    if isinstance(error, urllib.error.HTTPError):
        return TransportError(str(error), status=error.code,
                              retryable=error.code in RETRYABLE_STATUS,
                              retry_after=_retry_after_seconds(error),
                              provider_message=_provider_message(error, timeout))
    # A decode failure means the call SUCCEEDED and the body was not JSON -- a deterministic
    # property of that response, so a second identical request earns a second identical parse
    # error. (HTTPError is checked first: it is also an OSError.)
    if isinstance(error, ValueError):
        return TransportError(str(error), retryable=False)
    return TransportError(str(error), retryable=True)     # URLError/OSError: DNS, reset, timeout


def resolve_retries(raw: Optional[str], *, default: int = DEFAULT_RETRIES, warn=None) -> int:
    """A retry count in `[0, MAX_RETRIES]` from `raw`, else `default`. Mirrors `resolve_timeout`:
    nonsense gets the default rather than being passed through, and the cap exists because every
    extra attempt costs a full `timeout` plus a backoff inside a job that has to finish."""
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        if warn:
            warn(f"unparseable retry count {raw!r} -- using {default}")
        return default
    if value < 0:
        if warn:
            warn(f"retry count must be >= 0 (got {value}) -- using {default}")
        return default
    if value > MAX_RETRIES:
        if warn:
            warn(f"retry count {value} exceeds the {MAX_RETRIES} cap -- using {MAX_RETRIES}")
        return MAX_RETRIES
    return value


def backoff_delay(attempt: int, error: Optional[TransportError] = None) -> float:
    """Seconds to wait before attempt `attempt + 1` (0-based). A server `Retry-After` wins; otherwise
    exponential with EQUAL JITTER -- half the delay fixed, half random -- so several workers
    throttled by the same gateway do not march back in lockstep and re-throttle each other."""
    after = getattr(error, "retry_after", None)
    if after:
        return after
    ceiling = min(_BACKOFF_CAP, _BACKOFF_BASE * (2 ** attempt))
    return ceiling / 2 + random.random() * (ceiling / 2)


@dataclass(frozen=True)
class Deadline:
    """Monotonic time budget covering all attempts and backoff delays.

    min_attempt reserves enough time to start a retry. A socket timeout applies
    to each wait, so callers with a strict deadline must also check remaining()
    after reading the response."""

    at: float
    clock: Callable[[], float] = time.monotonic
    min_attempt: float = 0.0

    @classmethod
    def after(cls, seconds: float, *, clock: Callable[[], float] = time.monotonic,
              min_attempt: float = 0.0) -> "Deadline":
        """The deadline `seconds` from now on `clock`."""
        return cls(at=clock() + seconds, clock=clock, min_attempt=min_attempt)

    def remaining(self) -> float:
        return self.at - self.clock()

    def allows(self, delay: float = 0.0) -> bool:
        """Whether an attempt started `delay` seconds from now would still get its `min_attempt`."""
        left = self.remaining() - delay
        return left > 0 and left >= self.min_attempt

    def attempt_timeout(self, timeout: Optional[float], *,
                        label: str = "chat/completions") -> float:
        """This attempt's socket timeout: `timeout` capped at what remains (`timeout=None`, no
        per-request ceiling, gets the remainder). Raises `DeadlineExceeded` rather than starting
        an attempt `allows` would refuse. Read per ATTEMPT -- inside the callable `retrying`
        repeats -- so a retry after a backoff sleep gets what is left, not what was left."""
        if not self.allows():
            raise DeadlineExceeded(
                f"{label}: deadline spent ({max(self.remaining(), 0.0):.1f}s left; an attempt "
                f"needs {self.min_attempt:g}s)")
        remaining = self.remaining()
        return remaining if timeout is None else min(timeout, remaining)


def retrying(call: Callable[[], dict], *, retries: int = DEFAULT_RETRIES, sleep=time.sleep,
             warn=None, label: str = "chat/completions",
             deadline: Optional[Deadline] = None) -> dict:
    """Retry transient TransportError failures within the attempt and time limits.

    If a delay leaves no time for the next attempt, raise DeadlineExceeded
    without sleeping. The caller caps individual socket waits with attempt_timeout."""
    attempt = 0
    while True:
        try:
            return call()
        except TransportError as e:
            if not e.retryable or attempt >= retries:
                raise
            delay = backoff_delay(attempt, e)
            if deadline is not None and not deadline.allows(delay):
                raise DeadlineExceeded(
                    f"{label}: deadline spent after {attempt + 1} attempt(s), no retry fits in "
                    f"the {max(deadline.remaining(), 0.0):.1f}s left: {e}",
                    status=e.status, provider_message=e.provider_message) from e
            if warn:
                warn(f"{label} failed ({e}) -- retry {attempt + 1}/{retries} in {delay:.1f}s")
            sleep(delay)
            attempt += 1


def post_json(url: str, body: dict, headers: Dict[str, str], timeout: Optional[float], *,
              label: str = "chat/completions", local_only: bool = False,
              override_env: Optional[str] = None) -> dict:
    """Send a JSON request and return the decoded response.

    Forward the caller's consent override. Set local_only only when the caller
    has verified that the destination is local. A timeout of None lets the
    socket wait without a per-request cap."""
    _require_consent(url, label, local_only=local_only, override_env=override_env)
    with _observe_model(label, url, local_only=local_only) as observation:
        current_span = observation.span
        observation.requested(body)
        req = _request(url, body, headers, label, local_only=local_only,
                       override_env=override_env)
        try:
            _external_started(url, local_only)
            with _open_request(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                observation.outcome = "succeeded"
                observation.accept(payload)
                return payload
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise _failure(e, url, label, timeout, current_span) from e


def stream_json(url: str, body: dict, headers: Dict[str, str], timeout: Optional[float], *,
                label: str = "chat/completions.stream", local_only: bool = False,
                override_env: Optional[str] = None) -> Iterator[Optional[dict]]:
    """POST `body` and yield the server-sent events of the response as they arrive.

    `post_json`'s streaming twin, and the same four things it owns: the consent backstop (the
    same check with the same `override_env`, for the same reason), traceparent injection, the
    model span -- held open until the generator closes, so its duration is the stream's -- and
    failure classification. A status that arrives before the body is classified exactly as
    `post_json` classifies it, so `retrying` treats an attempt to OPEN a stream the way it treats
    any other call.

    WHAT IT YIELDS. Each `data:` payload, decoded, in order. A comment line (OpenRouter sends
    `: OPENROUTER PROCESSING` while a provider works) yields `None`: a heartbeat the caller may
    count, never content. `data: [DONE]` ends the stream. A server that ignored `stream: true` and
    answered `application/json` yields its one decoded body, so a caller handles a non-streaming
    provider (the local model stand-in, until it streams) without a second code path.

    WHAT IT DOES NOT DO. It does not interpret a payload: an in-band `{"error": ...}` is yielded
    like any other, because only the caller knows whether text has already reached someone. Nor
    does it bound the stream: `timeout` caps each socket READ -- an idle timeout, not a total --
    so a caller with a deadline checks it between events (`LlmAnswerer.answer_stream` does).

    CLOSING THE GENERATOR CLOSES THE RESPONSE. A stream is never returned to the connection pool
    (`keepalive._Response.close` only pools a fully read response, and a stream returns at
    `[DONE]` without reading the body's end), so the socket closes and the provider sees the
    disconnect -- which is what stops a generation nobody is reading, and its bill.
    """
    _require_consent(url, label, local_only=local_only, override_env=override_env)
    with _observe_model(label, url, local_only=local_only) as observation:
        current_span = observation.span
        observation.requested(body)
        req = _request(url, body, headers, label, local_only=local_only,
                       override_env=override_env)
        try:
            _external_started(url, local_only)
            resp = _open_request(req, timeout=timeout)
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise _failure(e, url, label, timeout, current_span) from e
        with resp:
            try:
                kind = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if kind != "text/event-stream":
                    payload = json.loads(resp.read().decode("utf-8"))
                    observation.outcome = "succeeded"
                    observation.accept(payload)
                    yield payload
                    return
                data: list = []
                while True:
                    raw = resp.readline()
                    if not raw:
                        return              # the server closed the stream without `[DONE]`
                    line = raw.decode("utf-8").rstrip("\r\n")
                    if line.startswith(":"):
                        yield None
                        continue
                    if line:
                        field, _, value = line.partition(":")
                        if field == "data":
                            data.append(value[1:] if value.startswith(" ") else value)
                        continue
                    if not data:
                        continue
                    payload, data = "\n".join(data), []
                    if payload.strip() == "[DONE]":
                        if observation.outcome != "failed":
                            observation.outcome = "succeeded"
                        # Return at once, not after reading the body's end: that read is bounded
                        # only per byte, so a server trickling after `[DONE]` would hold a
                        # finished answer behind it. The connection is closed rather than
                        # pooled, which costs a stream one handshake in many seconds.
                        return
                    decoded = json.loads(payload)
                    observation.accept(decoded)
                    yield decoded
            except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as e:
                # `HTTPException` too: a chunked body cut before its terminating chunk raises
                # `IncompleteRead` on plain http, which `keepalive` converts only for https.
                raise _failure(e, url, label, timeout, current_span) from e


def _require_consent(url: str, label: str, *, local_only: bool,
                     override_env: Optional[str]) -> None:
    """The consent backstop `post_json` describes, shared with `stream_json`."""
    destination = classify_destination(url, local_only=local_only)
    if acknowledgement_required(destination):
        require_external_model(label, override_env=override_env, detail=f"POST to {url!r}",
                               destination=destination)


def _request(url: str, body: dict, headers: Dict[str, str], label: str, *, local_only: bool,
             override_env: Optional[str]) -> urllib.request.Request:
    """The outbound request: the caller's headers plus a valid traceparent, and the consent
    re-check a reconnect on a reused socket runs before it sends the bytes again."""
    outbound_headers = dict(headers)
    try:
        traceparent = _TRACEPARENT_PROVIDER() if _TRACEPARENT_PROVIDER else None
        if isinstance(traceparent, str) and re.fullmatch(
                r"00-[0-9a-f]{32}-[0-9a-f]{16}-[0-9a-f]{2}", traceparent):
            outbound_headers["traceparent"] = traceparent
    except Exception:
        # Telemetry context is optional and never changes a model request's outcome.
        pass
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=outbound_headers, method="POST")
    req._cognition_reconnect_check = lambda: _require_consent(
        url, label, local_only=local_only, override_env=override_env)
    return req


def _failure(error: BaseException, url: str, label: str, timeout: Optional[float],
             current_span) -> TransportError:
    """A urllib/decode failure as the `TransportError` callers branch on, its status on the span."""
    try:
        classified = _classify(error, timeout)
    finally:
        if isinstance(error, urllib.error.HTTPError):
            error.close()
    _record_status(current_span, classified.status)
    # The provider's reason rides as an attribute and NOT in the message, which reaches
    # clients (see `TransportError.provider_message`).
    return TransportError(f"{label} call to {url!r} failed: {error}",
                          status=classified.status, retryable=classified.retryable,
                          retry_after=classified.retry_after,
                          provider_message=classified.provider_message)


def _record_status(current_span, status: Optional[int]) -> None:
    """Record the numeric HTTP status without affecting the request outcome."""
    if status is None or current_span is None:
        return
    try:
        current_span.set_attribute("http.response.status_code", status)
    except Exception:
        pass
