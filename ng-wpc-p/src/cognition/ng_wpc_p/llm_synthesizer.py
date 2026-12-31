"""Claim synthesis using an OpenAI-compatible chat endpoint.

Use resolve_synthesizer to load configuration. Each call renders the selected
prompt and the source span. Citations are restricted to the span's sequence
numbers. Transport errors and unusable responses have separate retry budgets.
An explicitly empty claim list is a valid response. For documents, empty
answers may be resampled to distinguish boilerplate from missing content."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

from cognition.llm_transport import (TransportError, auth_header, chat_completions_url, chat_policy, is_https,
                                    is_openrouter, last_resort_providers, post_json, primary_first,
                                    resolve_retries, resolve_timeout, resolve_zdr, retrying,
                                    stream_json)

from . import prompts
from .model_io import (span_text, claims_from_content, extract_json_object,  # noqa: F401  (re-exported)
                       parse_claims, render_messages, CLAIMS_SCHEMA)
from .segment import ClaimUnit
from .stream_guard import RUNAWAY, read_guarded_stream
from .synthesizer import SynthesisError, SynthesisResult
from .input_budget import estimate_prompt_tokens
from .telemetry import observe_extraction

OVERRIDE_ENV = "WPC_P_ALLOW_EXTERNAL_MODEL"

#: OpenRouter's OpenAI-compatible base. `/chat/completions` is appended to it.
DEFAULT_ENDPOINT = "https://openrouter.ai/api/v1"
#: OpenRouter model names have the form vendor/model.
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning"

#: "omit" is not an effort LEVEL -- it means send no `reasoning_effort` field at all.
_REASONING_EFFORTS = ("omit", "none", "low", "medium", "high", "xhigh")
DEFAULT_REASONING_EFFORT = "none"
DEFAULT_JSON_MODE = True
DEFAULT_JSON_SCHEMA = True
DEFAULT_GRANULARITY = "turn"

DEFAULT_RETRIES = 2

DEFAULT_MAX_TOKENS = 8192
UNIT_MAX_TOKENS = 4096

DEFAULT_PARSE_RETRIES = 2

DEFAULT_PRIMARY_RETRY_S = 20.0
MAX_PRIMARY_RETRY_S = 120.0

DEFAULT_RUNAWAY_CHARS = 2000
#: A guarded answer is also stopped once whitespace outside its strings runs past this many
#: characters: a strict JSON grammar allows unbounded whitespace, and one answer padded 24K
#: characters of it to the ceiling, where 224 normal answers never had more than 7 in a row.
RUNAWAY_GAP_CHARS = 256


def _warn(msg: str) -> None:
    print(f"[ng-wpc-p llm] {msg}", file=sys.stderr)


def _http_post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    """The default `_post` seam: a one-line delegation to the shared transport, kept as a named
    function because it is the single injection point this module's tests replace. The urllib
    request/decode, the endpoint normalization, and the retry classification it used to
    open-code all live in `cognition.llm_transport` now -- a second copy is how a
    provider-shaped bug gets fixed on one path and stays live on the other."""
    return post_json(url, body, headers, timeout, label="chat/completions",
                     override_env=OVERRIDE_ENV)


def _http_stream(url: str, body: dict, headers: dict, timeout: float):
    """Use the same label and consent setting for streaming and non-streaming calls."""
    return stream_json(url, body, headers, timeout, label="chat/completions",
                       override_env=OVERRIDE_ENV)


@dataclass
class LlmSynthesizer:
    """Extract claims with a compatible chat endpoint using bearer authentication.

    Pass options after endpoint and api_key by keyword."""

    endpoint: str
    api_key: str
    model: str = DEFAULT_MODEL
    json_mode: bool = DEFAULT_JSON_MODE
    #: With `json_mode` on, send `CLAIMS_SCHEMA` strictly instead of a bare JSON object.
    json_schema: bool = DEFAULT_JSON_SCHEMA
    #: OpenRouter-only routing policy; false cannot weaken account-wide ZDR.
    zdr: bool = True
    #: Per-task measurement above; "omit" suppresses the effort field.
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    timeout: float = 30.0
    #: See `DEFAULT_RETRIES` -- the POLICY is this caller's, the mechanism is the transport's.
    retries: int = DEFAULT_RETRIES
    #: None selects the granularity default; 0 sends no ceiling. See DEFAULT_MAX_TOKENS.
    max_tokens: Optional[int] = None
    #: Extra attempts when a response ARRIVES but cannot be read. Separate from
    #: `retries`, which is the transport's budget. See `synthesize`.
    parse_retries: int = DEFAULT_PARSE_RETRIES
    #: See `DEFAULT_PRIMARY_RETRY_S`; 0 sends the full provider policy from the first try.
    primary_retry_s: float = DEFAULT_PRIMARY_RETRY_S
    last_resort: Optional[tuple] = None
    #: See `DEFAULT_RUNAWAY_CHARS`. None selects the granularity default; 0 turns the guard off.
    runaway_chars: Optional[int] = None
    #: With the strict schema, allow only the seqs the unit shows in `source_seqs` and
    #: `dropped_as_noise`. None: on for turns and document chunks. See `_request_schema`.
    seq_enum: Optional[bool] = None
    prompt_version: str = prompts.DEFAULT_PROMPT_VERSION
    granularity: str = DEFAULT_GRANULARITY
    backend = "llm"
    render: Optional[Callable[[ClaimUnit, Sequence[str], str], List[dict]]] = None
    _post: Callable[[str, dict, dict, float], dict] = field(default=_http_post, repr=False)
    #: The streaming seam a guarded attempt reads (`_http_stream`); tests replace it.
    _stream: Callable = field(default=_http_stream, repr=False)
    #: Injected alongside `_post` so a retry test costs no wall-clock.
    _sleep: Callable[[float], None] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Bind the request contract to the prompt at CONSTRUCTION, not on the first live call.

        `model_io.parse_claims` expects `{"claims": [...], "dropped_as_noise": [...]}`, and the only thing
        that asks the model for that shape is the prompt -- so a version that never states a JSON
        contract (v1) cannot work here whether or not `json_mode` is on. With `json_mode` on there
        is a second, independent reason: an OpenAI-compatible endpoint 400s a `json_object`
        request whose messages never mention json. The honest place to say either is here, once,
        rather than as N identical `RuntimeError`s from N metered calls. Also promotes an unknown
        `prompt_version` from a first-synthesize failure to a construction failure."""
        self.zdr = resolve_zdr(self.zdr, setting="WPC_P_LLM_ZDR")
        self.json_schema = resolve_zdr(self.json_schema, setting="WPC_P_LLM_JSON_SCHEMA")
        if self.granularity not in ("unit", "turn", "chunk"):
            raise ValueError("granularity must be 'unit', 'turn' or 'chunk'")
        if self.max_tokens is None:
            self.max_tokens = UNIT_MAX_TOKENS if self.granularity == "unit" else DEFAULT_MAX_TOKENS
        if self.runaway_chars is None:
            self.runaway_chars = DEFAULT_RUNAWAY_CHARS if self.granularity == "turn" else 0
        if self.seq_enum is None:
            self.seq_enum = self.granularity in ("turn", "chunk")
        if self.render is None:
            if self.granularity == "chunk":
                from .document.render import render_document_messages
                self.render = render_document_messages
            else:
                from .turn_render import render_turn_messages
                self.render = render_turn_messages if self.granularity == "turn" else render_messages
        if "json" not in prompts.get_prompt(self.prompt_version).lower():
            raise ValueError(
                f"prompt_version {self.prompt_version!r} never states a JSON response contract, "
                f"but LlmSynthesizer parses one -- any answer it returned would not match the "
                f"parsed schema, and with json_mode on the endpoint would 400 every call. Use "
                f"{prompts.DEFAULT_PROMPT_VERSION!r} (or a later version that states one).")

    def _builtin_renderer(self):
        from .turn_render import render_turn_messages
        from .document.render import render_document_messages
        return any(self.render is renderer for renderer in
                   (render_messages, render_turn_messages, render_document_messages))

    @property
    def supports_exact_source_encoding(self):
        from .turn_render import render_turn_messages
        # A custom renderer must explicitly promise the codec AND provide its
        # exact literal-evidence seam. A class flag alone cannot make it safe.
        return (self.render is render_messages or self.render is render_turn_messages
                or (getattr(self.render, "supports_exact_source_encoding", False) is True
                    and callable(getattr(self.render, "source_text", None))))

    @property
    def cacheable_synthesis_result(self):
        # A per-chunk result artifact intentionally stores no submitted prompt.
        # Replaying one needs an independently reproducible evidence seam.
        return self._builtin_renderer() or callable(getattr(self.render, "source_text", None))

    def source_text(self, unit: ClaimUnit) -> str:
        """Return exactly the rendered source used by the grounding check."""
        custom_evidence = getattr(self.render, "source_text", None)
        if callable(custom_evidence):
            return custom_evidence(unit)
        if not self._builtin_renderer():
            raise ValueError("custom renderer evidence is carried by its SynthesisResult")
        if getattr(unit, "encoded_segments", None) is not None:
            from .conversation import window_literal_evidence
            return window_literal_evidence(unit)
        if self.granularity == "turn":
            from .turn_render import render_turn_text
            return render_turn_text(unit)
        if self.granularity == "chunk":
            from .document.render import render_document_text
            return render_document_text(unit)
        return span_text(unit)

    def _shown_seqs(self, unit: ClaimUnit) -> List[int]:
        return sorted({int(seq) for seq in unit.seqs
                       if not isinstance(seq, bool) and float(seq).is_integer()})

    def _request_schema(self, unit: ClaimUnit) -> dict:
        """`CLAIMS_SCHEMA`, narrowed with `seq_enum` so both seq arrays may hold only the seqs this
        unit shows. A per-event window shows one label, yet answers list hundreds of line
        or paragraph numbers from inside a tool output in `dropped_as_noise`, which no consumer can
        use and which, now and then, the model keeps counting to the output ceiling."""
        schema = deepcopy(CLAIMS_SCHEMA)
        seqs = self._shown_seqs(unit) if self.seq_enum else []
        if seqs:
            # `maxItems` as well as `enum`: allowed only one value, the model can repeat it until
            # the output ceiling (`7, 7, 7, ...`), so neither array may outgrow the shown seqs.
            for array in (schema["properties"]["claims"]["items"]["properties"]["source_seqs"],
                          schema["properties"]["dropped_as_noise"]):
                array["items"]["enum"] = list(seqs)
                array["maxItems"] = len(seqs)
        return schema

    @property
    def streams(self) -> bool:
        """Whether a guarded attempt may stream. A caller that replaced only `_post`
        owns the transport (a test stub, a harness, a local stand-in), and streaming would go
        around it, so the guard needs `_stream` replaced too, or both left as shipped."""
        return self._stream is not _http_stream or self._post is _http_post

    @property
    def openrouter_zdr(self) -> Optional[bool]:
        """Effective request-level policy; None for other providers."""
        return self.zdr if is_openrouter(self.endpoint) else None

    def synthesize(self, unit: ClaimUnit, context: Sequence[str] = ()) -> SynthesisResult:
        if not unit.joined_text():
            return SynthesisResult(dropped_as_noise=list(unit.seqs),
                                   attestation_text=None if self._builtin_renderer() else "")

        messages = self.render(unit, context, self.prompt_version)
        # One logical extraction, including its bounded transport/parse retries.
        # Provider attempts and exact reported usage remain in llm_transport.
        started, result, failure = time.perf_counter(), None, "none"
        try:
            result = self._synthesize(unit, messages)
            return result
        except SynthesisError as error:
            failure = error.code
            raise
        except TransportError as error:
            status = error.status
            failure = (f"provider_http_{status}" if status in {
                400, 401, 402, 403, 404, 408, 413, 422, 429, 500, 502, 503, 504
            } else "provider_http_other" if status is not None else "provider_transport")
            raise
        except BaseException:
            failure = "unclassified"
            raise
        finally:
            try:
                observe_extraction(estimate_prompt_tokens(messages),
                                   len(result.claims) if result is not None else None,
                                   time.perf_counter() - started, failure)
            except Exception:
                pass  # A custom renderer/telemetry failure cannot change extraction.

    def _synthesize(self, unit: ClaimUnit, messages: list[dict]) -> SynthesisResult:
        attestation = None
        if not self._builtin_renderer():
            custom_evidence = getattr(self.render, "source_text", None)
            attestation = (custom_evidence(unit) if callable(custom_evidence) else "\n".join(
                row["content"] if isinstance(row.get("content"), str)
                else json.dumps(row.get("content"), ensure_ascii=False)
                for row in messages if row.get("role") != "system"))
        body = {"model": self.model, "messages": messages}
        # Ours, not the provider's. See DEFAULT_MAX_TOKENS for why an absent ceiling is a
        # choice rather than a default.
        if self.max_tokens:
            body["max_tokens"] = int(self.max_tokens)
        # `response_format` is an OpenAI-family parameter that OpenRouter forwards to whichever
        # provider serves the slug. One that does not implement it rejects the request outright,
        # so it is suppressible: the prompt (v2) states the envelope in words, so dropping the
        # flag costs schema *enforcement*, not schema *instruction*. Off => the model is merely
        # asked -- which is why the response goes through `model_io.extract_json_object` rather
        # than a bare `json.loads`: with nothing enforcing syntax, a fence or a preamble is
        # ordinary model behavior and must not cost the claim unit. Shared with the Ollama
        # transport, which has no enforcement available to it at all.
        if self.json_mode:
            body["response_format"] = (
                {"type": "json_schema",
                 "json_schema": {"name": "wpc_claims", "strict": True, "schema": self._request_schema(unit)}}
                if self.json_schema else {"type": "json_object"})
        # Reasoning policy is model/task specific; see DEFAULT_REASONING_EFFORT.
        body.update(chat_policy(self.endpoint, self.reasoning_effort, zdr=self.zdr, model=self.model))
        if self.json_mode and self.json_schema and is_openrouter(self.endpoint):
            body["provider"]["require_parameters"] = True
        # `mode="bearer"` picks the auth header AND the route in one value, so they cannot be
        # mismatched independently -- see `llm_transport._ROUTE_PATHS`.
        headers = auth_header(self.api_key, mode="bearer")
        url = chat_completions_url(self.endpoint, mode="bearer")
        def once(post) -> dict:
            pause = {} if self._sleep is None else {"sleep": self._sleep}
            last_resort = (last_resort_providers(self.endpoint, self.model)
                           if self.last_resort is None else tuple(self.last_resort))
            return retrying(lambda: primary_first(post, url, body, headers, self.timeout,
                                                  budget_s=self.primary_retry_s, last_resort=last_resort,
                                                  warn=_warn, **pause),
                            retries=self.retries, warn=_warn, **pause)

        def guarded(limit: int):
            # Streamed, so the answer can be stopped while it is written (`stream_guard`). Whatever
            # body `primary_first` sends -- pinned, the policy, the last resort -- streams.
            return lambda u, b, h, t: read_guarded_stream(self._stream(u, {**b, "stream": True}, h, t),
                                                          limit, RUNAWAY_GAP_CHARS)

        last: Optional[BaseException] = None
        empty: Optional[SynthesisResult] = None
        reason = ""
        attempts = max(0, self.parse_retries) + 1
        for attempt in range(attempts):
            if attempt:
                _warn(f"{reason} -- retrying ({attempt} of {attempts - 1})")
                if isinstance(last, SynthesisError) and last.code == "output_token_ceiling":
                    # Repair a repetitive/truncated answer, not the source or model budget.
                    # Every original user/tool message remains unchanged on the retry.
                    repaired = deepcopy(messages)
                    instruction = ("\n\nOUTPUT BUDGET REPAIR: the previous answer exceeded its "
                                   "output limit. Return one complete finite JSON object. Emit "
                                   "each distinct fact once; repeated identical statements in "
                                   "the source are not additional claims. Preserve every distinct "
                                   "fact and its supporting source_seqs. Do not enumerate repeated "
                                   "copies or add commentary.")
                    if repaired and repaired[0].get("role") == "system" and isinstance(repaired[0].get("content"), str):
                        repaired[0]["content"] += instruction
                    else:
                        repaired.insert(0, {"role": "system", "content": instruction.strip()})
                    body["messages"] = repaired
            # Every attempt but the last is guarded: a runaway it stops is resampled, and the last
            # one may run to the ceiling as before, so the guard never costs an answer.
            limit = self.runaway_chars if self.streams and attempt < attempts - 1 else 0
            response = once(guarded(limit) if limit else self._post)
            try:
                choice = response["choices"][0]
                content = choice["message"]["content"]
            except (KeyError, IndexError, TypeError) as e:
                raise SynthesisError("malformed_response",
                                     f"malformed chat/completions response: {response!r}") from e
            if isinstance(choice, dict) and choice.get("finish_reason") == RUNAWAY:
                # The same code as a ceiling hit, so the next attempt carries the output repair
                # instruction. No content in the message: it is the runaway, and tenant-derived.
                written = (response.get("stream_stats") or {}).get("content_chars")
                reason = (f"answer stopped: a JSON string ran past {limit} characters or "
                          f"whitespace past {RUNAWAY_GAP_CHARS}")
                last = SynthesisError(
                    "output_token_ceiling",
                    f"synthesizer stopped an answer after {written} characters because a JSON "
                    f"string in it ran past {limit} characters (a claim that does not end: an "
                    f"enumeration, a count or a copied output) or whitespace between its values "
                    f"ran past {RUNAWAY_GAP_CHARS}; resampling with the output repair "
                    f"instruction", attempts=attempt + 1)
                continue
            if isinstance(choice, dict) and choice.get("finish_reason") == "length":
                reason = "response hit the output-token ceiling"
                last = SynthesisError(
                    "output_token_ceiling",
                    f"synthesizer response hit the output-token ceiling "
                    f"(finish_reason='length') and was cut off mid-object. This is a BUDGET "
                    f"failure: raise `max_tokens` (currently "
                    f"{self.max_tokens or 'unset -- the provider default applies'}) or segment "
                    f"the unit smaller. Content: {content!r}", attempts=attempt + 1)
                continue
            if choice.get("finish_reason") == "error" or not isinstance(content, str) or not content.strip():
                reason = "provider returned an incomplete completion"
                last = SynthesisError("provider_incomplete",
                                      f"{reason}: finish_reason={choice.get('finish_reason')!r} "
                                      f"content_type={type(content).__name__} content={content!r}",
                                      attempts=attempt + 1)
                continue
            # Extracted ONCE and carried into `parse_claims`, rather than probed here and re-parsed
            # by `claims_from_content`: two call sites also meant two copies of the no-JSON message,
            # one of which the tests match on, and a divergence between them would be invisible.
            payload = extract_json_object(content)
            if payload is None:
                reason = "response contained no JSON object"
                last = SynthesisError(
                    "no_json_object",
                    f"synthesizer response contained no JSON object (a markdown fence or a "
                    f"preamble is tolerated, malformed JSON is not): {content!r}", attempts=attempt + 1)
                continue
            try:
                result = parse_claims(payload, unit)
                result.attestation_text = attestation
            except SynthesisError as e:
                if e.code != "no_claims_key":
                    raise
                reason = "response had no 'claims' key"
                e.attempts = attempt + 1
                last = e
                continue
            if result.claims:
                return result
            if self.granularity != "chunk":
                _warn("empty claims for non-empty unit")
                return result
            coherent = (not (payload.get("claims") or [])
                        and set(unit.seqs) <= set(result.dropped_as_noise))
            result.empty = "noise" if coherent else "unexplained"
            reason = "empty answer for a non-empty document chunk"
            empty = result
        if empty is not None:
            # A readable answer arrived, so the document does not fail on this chunk; what it
            # lost is recorded on the result instead (`document.claims`), never only here.
            _warn(f"empty claims for non-empty document chunk after {attempts} "
                  f"attempt(s): {empty.empty}")
            return empty
        raise last if last is not None else RuntimeError("synthesizer produced no attempt")


def resolve_synthesizer(spec: Optional[dict] = None) -> LlmSynthesizer:
    """Build a synthesizer from explicit settings, environment variables and defaults.

    Authentication requires an API key. Model calls may incur charges.
    """
    spec = spec or {}
    kind = spec.get("kind", "openrouter")
    if kind != "openrouter":
        # One backend, so anything else is a caller error rather than a backend to dispatch on.
        # No spelling is aliased and none is redirected by name: `kind` reaches here only from an
        # in-code spec, never from configuration, so a wrong value is a code bug whose fix is to
        # read this signature -- not a deployment carrying something stale.
        raise ValueError(f"unknown synthesizer kind {kind!r}; expected 'openrouter'")
    endpoint = spec.get("endpoint") or os.getenv("WPC_P_LLM_ENDPOINT") or DEFAULT_ENDPOINT
    api_key = (spec.get("api_key") or os.getenv("WPC_P_LLM_API_KEY")
               or os.getenv("OPENROUTER_API_KEY"))
    if not api_key:
        raise RuntimeError(
            "LlmSynthesizer needs a bearer token -- set WPC_P_LLM_API_KEY (or OPENROUTER_API_KEY), "
            "or pass api_key explicitly")
    if not is_https(endpoint):
        # The bearer token rides in a request header, so a plaintext endpoint would put it on the
        # wire in cleartext. Refuse rather than downgrade -- the same call every caller on this
        # transport makes, which is why `is_https` is shared rather than re-spelled per module.
        raise RuntimeError(
            f"WPC_P_LLM_ENDPOINT must be https:// (got {endpoint!r}) -- the bearer token would be "
            f"sent in cleartext")
    model = spec.get("model") or os.getenv("WPC_P_LLM_MODEL") or DEFAULT_MODEL
    granularity = spec.get("granularity") or os.getenv("WPC_P_LLM_GRANULARITY") or DEFAULT_GRANULARITY
    raw_max = spec.get("max_tokens")
    # Which of the two sources the bad value came from, so the error names the thing the operator
    # can actually go and change. Naming the env var unconditionally sends someone who passed
    # `{"max_tokens": "lots"}` in a spec to grep for a variable they never set.
    max_source = "max_tokens in the spec"
    if raw_max is None:
        raw_max = os.getenv("WPC_P_LLM_MAX_TOKENS")
        max_source = "WPC_P_LLM_MAX_TOKENS"
    max_tokens: Optional[int] = None
    if raw_max not in (None, ""):
        try:
            max_tokens = int(raw_max)
        except (TypeError, ValueError):
            raise ValueError(f"{max_source} must be an integer, got {raw_max!r}")
        if max_tokens < 0:
            raise ValueError(f"{max_source} cannot be negative, got {max_tokens}")
    # A spec is caller data, so {"timeout": []} must fall back rather than crash the resolve; the
    # shared resolver rejects 0/negative/unparseable identically for every caller.
    timeout = resolve_timeout(spec.get("timeout") or os.getenv("WPC_P_LLM_TIMEOUT"),
                              warn=lambda m: _warn(f"WPC_P_LLM_TIMEOUT: {m}"))
    retries = resolve_retries(spec.get("retries") if spec.get("retries") is not None
                              else os.getenv("WPC_P_LLM_RETRIES"),
                              default=DEFAULT_RETRIES,
                              warn=lambda m: _warn(f"WPC_P_LLM_RETRIES: {m}"))
    parse_retries = resolve_retries(spec.get("parse_retries") if spec.get("parse_retries") is not None
                                    else os.getenv("WPC_P_LLM_PARSE_RETRIES"),
                                    default=DEFAULT_PARSE_RETRIES,
                                    warn=lambda m: _warn(f"WPC_P_LLM_PARSE_RETRIES: {m}"))
    # The one field where an explicit `False` in the spec must WIN over a truthy env var (it is a
    # boolean, so `spec.get(k) or env` -- every sibling's shape -- would read "off" as "unset" and
    # silently hand the decision back to the environment). `None` still falls through, so a
    # serialized config carrying `{"json_mode": null}` means ABSENT, the same as omitting the key.
    raw_json_mode = spec.get("json_mode")
    if raw_json_mode is None:
        raw_json_mode = os.getenv("WPC_P_LLM_JSON_MODE", str(DEFAULT_JSON_MODE))
    json_mode = str(raw_json_mode).strip().lower() in ("1", "true", "on", "yes")
    raw_zdr = spec.get("zdr")
    if raw_zdr is None:
        raw_zdr = os.getenv("WPC_P_LLM_ZDR", "on")
    zdr = resolve_zdr(raw_zdr, setting="WPC_P_LLM_ZDR")
    effort = str(spec.get("reasoning_effort")
                 or os.getenv("WPC_P_LLM_REASONING_EFFORT")
                 or DEFAULT_REASONING_EFFORT).strip().lower()
    if effort not in _REASONING_EFFORTS:     # never guess a level: an unknown one is a 400 per unit
        effort = DEFAULT_REASONING_EFFORT
    prompt_version = spec.get("prompt_version") or os.getenv(
        "WPC_PROMPT_VERSION", prompts.DEFAULT_PROMPT_VERSION)
    raw_json_schema = spec.get("json_schema")
    if raw_json_schema is None:
        raw_json_schema = os.getenv("WPC_P_LLM_JSON_SCHEMA", str(DEFAULT_JSON_SCHEMA))
    json_schema = resolve_zdr(raw_json_schema, setting="WPC_P_LLM_JSON_SCHEMA")
    primary_retry_s = _primary_retry_seconds(spec.get("primary_retry_s"))
    return LlmSynthesizer(endpoint=endpoint, api_key=api_key, json_mode=json_mode,
                          json_schema=json_schema, model=model,
                          timeout=timeout, retries=retries, prompt_version=prompt_version,
                          reasoning_effort=effort, max_tokens=max_tokens,
                          parse_retries=parse_retries, granularity=granularity, zdr=zdr,
                          primary_retry_s=primary_retry_s,
                          runaway_chars=_runaway_chars(spec.get("runaway_chars")),
                          seq_enum=_seq_enum(spec.get("seq_enum")))


def _seq_enum(raw) -> Optional[bool]:
    """`WPC_P_LLM_SEQ_ENUM` (or the spec's value): on/off, or None for the granularity default."""
    if raw is None:
        raw = os.getenv("WPC_P_LLM_SEQ_ENUM")
    if raw is None or str(raw).strip() == "":
        return None
    return resolve_zdr(raw, setting="WPC_P_LLM_SEQ_ENUM")


def _runaway_chars(raw) -> Optional[int]:
    """`WPC_P_LLM_RUNAWAY_CHARS` (or the spec's value): a whole number >= 0, or None for the
    granularity default. A bad value warns and takes the default rather than turning the guard
    off, or onto every short claim, by typo."""
    source = "runaway_chars in the spec"
    if raw is None:
        raw, source = os.getenv("WPC_P_LLM_RUNAWAY_CHARS"), "WPC_P_LLM_RUNAWAY_CHARS"
    if raw is None or str(raw).strip() == "":
        return None
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        value = -1
    if value != 0 and not 200 <= value <= 100_000:
        _warn(f"{source}: {raw!r} is not 0 or a character count in 200..100000 -- using the "
              f"granularity default")
        return None
    return value


def _primary_retry_seconds(raw) -> float:
    """`WPC_P_PRIMARY_RETRY_S` (or the spec's value): finite and >= 0, else the default with a
    warning, because a typo must not silently turn the primary retry off or make it unbounded."""
    source = "primary_retry_s in the spec"
    if raw is None:
        raw, source = os.getenv("WPC_P_PRIMARY_RETRY_S"), "WPC_P_PRIMARY_RETRY_S"
    if raw is None or str(raw).strip() == "":
        return DEFAULT_PRIMARY_RETRY_S
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = float("nan")
    if not math.isfinite(value) or value < 0 or value > MAX_PRIMARY_RETRY_S:
        _warn(f"{source}: {raw!r} is not a number of seconds in 0..{MAX_PRIMARY_RETRY_S:g} -- "
              f"using {DEFAULT_PRIMARY_RETRY_S:g}")
        return DEFAULT_PRIMARY_RETRY_S
    return value
