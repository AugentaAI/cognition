"""NG — the LLM for the SAMPLED prose layer.

NG's STRUCTURE is deterministic — which engrams/skills/roles exist, their ids, membership, and
the persisted snapshot/digest are a pure function of (content, ordered activation history, t_now).
This module supplies the OPTIONAL abstractive prose refiner that layers on top: it rewrites skill
titles/steps (`skills.llm_skill_prose`) and role mandates/titles (`agents.refine_role_with_llm`)
into fluent imperative prose via an LLM. An entailment gate over the output is OPT-IN
(`NEUROGENESIS_LLM_GATE`) and OFF by default: the lexical gate rejected faithful syntheses while
admitting fabricated ones, so it cost more prose than it protected. The prompt's
"use only information explicitly supported by the notes" is the default guard. It NEVER touches
structure, ids, or the snapshot, only the client-facing text — so
replay determinism holds and content-hash ids (which hash the supporting exp-nodes, not the
summary) can't be destabilized by sampling.

`build_llm` returns a callable for an OpenAI-compatible `chat/completions` endpoint
(OpenRouter by default). It requires an API key and consent to send text to an external
model. The engram layer also requires `NEUROGENESIS_LLM_PROSE=on`. Unavailable models,
empty replies and rejected summaries leave the deterministic extractive prose in place.

Environment settings
  NEUROGENESIS_LLM_PROSE             off (default) | on. Other values warn and stay off.
                                     Enabling prose also requires a key and consent.
  NEUROGENESIS_LLM_API_KEY           required together with consent (and, with
                                     NEUROGENESIS_LLM_PROSE=on, for summaries). Sent as
                                     `Authorization: Bearer`. Falls back to OPENROUTER_API_KEY so
                                     one variable can serve every LLM caller in `cognition`.
  NEUROGENESIS_LLM_ENDPOINT          OpenAI-compatible base URL (default DEFAULT_ENDPOINT,
                                     OpenRouter). https ONLY — the key rides in a header, so a
                                     plaintext scheme is refused. A pasted "/chat/completions"
                                     tail is stripped, so copying the documented URL works.
  NEUROGENESIS_LLM_MODEL             model SLUG. OpenRouter slugs are NAMESPACED
                                     `vendor/model`; a bare deployment name is rejected as
                                     unknown — check this first on a 400. Unset, the ENGRAM
                                     prose layer asks DEFAULT_PROSE_MODEL (ScaleDown's
                                     `scaledown/summarize`) and every other caller of
                                     `build_llm` asks DEFAULT_MODEL. A SUMMARIZATION model
                                     (`SUMMARIZER_MODELS`) is asked with prompt s1 -- a system
                                     message and the member claims, plain prose back -- and
                                     sent no reasoning field (`llm_transport.takes_reasoning`).
  NEUROGENESIS_LLM_ZDR              on (default) | off; OpenRouter routing only. Invalid raises.
  NEUROGENESIS_LLM_REASONING_EFFORT  omit | none | low | medium | high (default) | xhigh.
                                     OpenRouter none sends reasoning.enabled=false.
                                     Invalid effort falls back to high, warned.
  NEUROGENESIS_LLM_TIMEOUT           optional per-request ceiling in seconds. UNSET by default
                                     (no per-request timeout). Unparseable, non-positive
                                     or non-finite values warn and leave the timeout unset.
  NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS
                                     wall-clock budget for one pass in seconds, starting
                                     at preparation. Each attempt is capped at what remains.
                                     Unparseable, non-positive or non-finite settings warn
                                     and fall back to the default of 1800 seconds.
  NEUROGENESIS_LLM_PROSE_CONCURRENCY
                                     how many engram prose requests one pass keeps in flight,
                                     default 1 (one at a time). Only the request runs
                                     concurrently; prompts are built and answers parsed, gated
                                     and applied on the calling thread, each as its request
                                     finishes. Requests start hottest engram first, so a spent
                                     budget leaves the coldest engrams extractive. Capped at
                                     MAX_PROSE_CONCURRENCY; unparseable/non-positive => 1,
                                     warned.
  NEUROGENESIS_LLM_PROSE_MAX_IN_FLIGHT
                                     how many prose requests this PROCESS keeps in flight,
                                     across concurrent passes. Unset means no cap. A request
                                     waits for a slot within its pass's budget; one that never
                                     gets one keeps extractive prose. Unparseable/non-positive
                                     => 1, warned: a typo must not lift the cap.
  NEUROGENESIS_LLM_MAX_TOKENS        optional output ceiling, sent as `max_tokens`.
                                     UNSET by default (no cap): the completion budget also pays
                                     for reasoning tokens, so too low a cap yields empty or
                                     truncated content — tokens spent, prose lost. Set it only
                                     when a hard cost ceiling matters more than the prose.
                                     Unparseable/non-positive => no cap, warned.
  NEUROGENESIS_LLM_GATE              "off" (default: the model's non-empty insight is kept) |
                                     "lexical" (dependency-free token heuristic) | "nli" (learned
                                     cross-encoder, cross-encoder/nli-deberta-v3-base; needs
                                     transformers+torch).
                                     A gate that was ASKED FOR and cannot be honored -- `nli`
                                     unavailable, or an unknown value -- disables the prose layer,
                                     warned: an opt-in safety control fails closed, never open.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from cognition.llm_transport import (Deadline, DeadlineExceeded, TransportError, auth_header,
                                    chat_completions_url, chat_policy, external_model_allowed,
                                    is_https, normalize_endpoint, post_json, resolve_retries,
                                    resolve_timeout, resolve_zdr, retrying, takes_reasoning,
                                    warn_external_model_blocked)

from .prose_prompts import DEFAULT_PROSE_VERSION, SUMMARIZER_VERSIONS, get_prose_prompt

#: Per-caller override for the transport's external model consent setting.
#: Prose requests send consolidated node text after the digest is computed.
OVERRIDE_ENV = "NEUROGENESIS_ALLOW_EXTERNAL_MODEL"

EntailmentGate = Callable[[str, List[str]], Tuple[float, float]]  # (hypothesis, supporting) -> (entail, contradict)

#: Prompt versions that still ask for a `prospective` open loop. v4 dropped it; these remain
#: resolvable so an engram rendered under them reproduces exactly.
_PROSPECTIVE_VERSIONS = frozenset({"v2", "v3"})

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_SCAFFOLD = set(
    "the a an and or of to in on for with from that this it is are was were be been being as at by "
    "you your our their they we i he she them his her its ok okay yes no thanks hi hello hey please "
    "then now here there so but if when while into over under about".split()
)
_NEG_CUES = {"not", "no", "never", "cannot", "without", "avoid", "dont", "doesnt",
             "didnt", "wont", "cant", "isnt", "arent", "lacks", "stop"}


def _content_tokens(text: str) -> List[str]:
    return [t for t in _TOKEN.findall((text or "").lower()) if t not in _SCAFFOLD and len(t) > 1]


def _norm_tokens(text: str) -> List[str]:
    """Ordered content tokens (apostrophes stripped so n't-contractions normalise)."""
    return _content_tokens((text or "").replace("'", ""))


def _stem_eq(a: str, b: str) -> bool:
    """Light morphological match: equal, or one is a >=3-char prefix of the other (tests~test,
    manages~manage, runs~run) — fixes overlap's paraphrase misses."""
    if a == b:
        return True
    lo = min(len(a), len(b))
    return lo >= 3 and (a.startswith(b) or b.startswith(a))


def _negated_targets(tokens: List[str]) -> set:
    """Content tokens that fall under a negation cue (the next content token after the cue)."""
    out = set()
    for i, t in enumerate(tokens):
        if t in _NEG_CUES and i + 1 < len(tokens):
            out.add(tokens[i + 1])
    return out


class LexicalEntailment:
    """Deterministic, dependency-free entailment heuristic: coverage for support, plus a
    negation-scope check for contradiction. Catches explicit-negation reversals that plain token
    overlap waves through. Returns (entail, contradict) in [0,1]."""

    def __call__(self, hypothesis: str, supporting: List[str]) -> Tuple[float, float]:
        h = _norm_tokens(hypothesis)
        if not h:
            return 0.0, 0.0
        h_neg = _negated_targets(h)
        h_pos = [t for t in h if t not in h_neg]
        src: set = set()
        for s in supporting:
            src.update(_norm_tokens(s))
        grounded = sum(1 for t in h_pos if any(_stem_eq(t, s) for s in src))
        entail = grounded / len(h_pos) if h_pos else 0.0
        contradict = 0.0
        for s in supporting:
            st = _norm_tokens(s)
            s_neg = _negated_targets(st)
            s_pos = {t for t in st if t not in s_neg}
            if (h_neg & s_pos) or (s_neg & set(h_pos)):
                contradict = 1.0
                break
        return entail, contradict


def hf_nli(model: str = "cross-encoder/nli-deberta-v3-base",
           contra_scope: str = "joined") -> EntailmentGate:
    """Learned NLI cross-encoder gate (premise=notes, hypothesis=summary). Deterministic given pinned
    weights (eval / no_grad / argmax). Optional — requires transformers+torch (present via
    sentence-transformers) and the model baked into the image. `contra_scope="joined"` judges
    contradiction against the joined evidence (fusion-robust; the calibrated choice for abstractive
    engram synthesis); "per_note" is the strictest per-note max."""
    import torch  # noqa: F401  (local import: optional dependency)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    net = AutoModelForSequenceClassification.from_pretrained(model).eval()
    id2label = {i: l.lower() for i, l in net.config.id2label.items()}
    ent_i = next(i for i, l in id2label.items() if "entail" in l)
    con_i = next(i for i, l in id2label.items() if "contra" in l)

    def _gate(hypothesis: str, supporting: List[str]) -> Tuple[float, float]:
        if not hypothesis or not supporting:
            return 0.0, 0.0
        import torch
        joined = "\n".join(supporting)
        premises = list(supporting) + [joined]
        enc = tok(premises, [hypothesis] * len(premises),
                  return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            probs = net(**enc).logits.softmax(-1)
        entail = float(probs[:, ent_i].max())
        if contra_scope == "joined":
            contradict = float(probs[-1, con_i])
        else:
            contradict = float(probs[: len(supporting), con_i].max())
        return entail, contradict

    return _gate


def _http_post_json(url: str, body: dict, headers: dict, timeout: Optional[float]) -> dict:
    """POST a JSON body, return the decoded JSON response. Raises on any transport/decode
    failure — the generator closure catches and degrades to "".

    A one-line delegation to `llm_transport.post_json`, kept as a named function ONLY because it is
    the single monkeypatch seam this module's tests use. The urllib request/decode it used to
    open-code is the shared transport's job; keeping a second copy is how a provider-shaped bug gets
    fixed in one place and stays live in the other, which is the whole reason that module exists.

    `override_env` is passed so the transport's tenancy-boundary backstop resolves consent with the same
    tri-state precedence `build_llm` already used — otherwise a narrow grant (prose allowed alone,
    no shared `on`) would build a generator that is refused at the wire."""
    return post_json(url, body, headers, timeout, label="chat/completions",
                     override_env=OVERRIDE_ENV)


#: OpenRouter's OpenAI-compatible base. `/chat/completions` is appended to it.
DEFAULT_ENDPOINT = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning"
#: Default for engram prose when NEUROGENESIS_LLM_MODEL is unset.
DEFAULT_PROSE_MODEL = "scaledown/summarize"
#: Slug prefixes of SUMMARIZATION models: steered only by a system message, plain prose back, no
#: JSON envelope. Their engram prose is asked with prompt s1 (`prose_version_for`).
SUMMARIZER_MODELS = ("scaledown/summarize",)


def prose_version_for(model: Optional[str]) -> str:
    """The prose prompt version a model is asked with: s1 for a summarization model, which cannot
    be asked for v4's JSON envelope, and DEFAULT_PROSE_VERSION for every chat model."""
    return "s1" if (model or "").lower().startswith(SUMMARIZER_MODELS) else DEFAULT_PROSE_VERSION


_REASONING_EFFORTS = ("omit", "none", "low", "medium", "high", "xhigh")
DEFAULT_REASONING_EFFORT = "high"
_failure_warned = False  # one runtime warning per process, not per engram
#: Guards the once-only warning flags `generate` sets. A pass may run its requests on several
#: threads (NEUROGENESIS_LLM_PROSE_CONCURRENCY), and an unguarded check-then-set would let two
#: of them both warn.
_WARN_LOCK = threading.Lock()

#: NEUROGENESIS_LLM_PROSE_MAX_IN_FLIGHT: the process-wide prose request slots, as
#: (the setting they were built from, the semaphore), built on first use and rebuilt only if the
#: setting changes, so an unreadable one warns once. A generator keeps the semaphore it was built
#: with, so a release always returns to the one its acquire took.
PROSE_MAX_IN_FLIGHT_ENV = "NEUROGENESIS_LLM_PROSE_MAX_IN_FLIGHT"
_PROCESS_SLOTS: Optional[Tuple[str, threading.BoundedSemaphore]] = None
_PROCESS_SLOTS_LOCK = threading.Lock()

#: Endpoint normalization is `llm_transport.normalize_endpoint` — this alias is kept because it is
#: the name this module's tests and warnings refer to.
_normalize_endpoint = normalize_endpoint


def _warn(msg: str) -> None:
    print(f"[ng-engine llm] {msg}", file=sys.stderr)


# ── Why a prose request ended extractive ──────────────────────────────────────────────
#
# Each failed request leaves its engram on the extractive summary. The optional
# `on_failure(code)` callback receives a bounded code without prompts, answers,
# member text or provider messages. Callback exceptions do not change the prose.

#: The stage each code fails at, in the processing vocabulary (`synthesis` for the request and its
#: answer, `parse` for an answer outside the output contract, `validation` for one the layer
#: refused). `provider_http_<status>` codes are `synthesis` too; `prose_failure_stage` knows them.
PROSE_FAILURE_STAGES: Dict[str, str] = {
    "provider_transport": "synthesis",    # no HTTP status: DNS, reset, refused
    "timeout": "synthesis",               # a socket timeout, or the pass's prose budget spent
    "malformed_response": "synthesis",    # no choice/content in the envelope, or a body that is not JSON
    "output_token_ceiling": "synthesis",  # empty content, finish_reason=length
    "provider_incomplete": "synthesis",   # empty content otherwise
    "no_json_object": "parse",            # no JSON envelope and no statement to salvage
    "validation_rejected": "validation",  # an empty insight, or an opt-in gate's refusal
    "unclassified": "other",
}
_PROVIDER_HTTP = re.compile(r"provider_http_[45]\d{2}")


def prose_failure_stage(code: str) -> Optional[str]:
    """The stage `code` fails at, or None when it is not one this layer reports."""
    if isinstance(code, str) and _PROVIDER_HTTP.fullmatch(code):
        return "synthesis"
    return PROSE_FAILURE_STAGES.get(code) if isinstance(code, str) else None


def _report(on_failure: Optional[Callable[[str], None]], code: str) -> None:
    if on_failure is None:
        return
    try:
        on_failure(code)
    except Exception:  # noqa: BLE001 — fail open: a diagnostic must not change the prose
        pass


def _request_failure_code(exc: BaseException) -> str:
    """Classify a failed request by type and status, never by message text."""
    status = getattr(exc, "status", None)
    if type(status) is int and 400 <= status <= 599:
        return f"provider_http_{status}"
    cause = exc.__cause__
    if isinstance(cause, TimeoutError) or isinstance(getattr(cause, "reason", None), TimeoutError):
        return "timeout"
    if isinstance(cause, ValueError):         # the call succeeded and its body was not JSON
        return "malformed_response"
    if isinstance(exc, TransportError):
        return "provider_transport"
    if isinstance(exc, (KeyError, IndexError, TypeError, AttributeError)):
        return "malformed_response"           # a JSON body without choices[0].message.content
    return "unclassified"


class ProseFailures:
    """A thread-safe tally of prose failure codes, for one pass. `add` is the `on_failure` hook;
    `counts` is what the pass reports (`{code: n}`, codes sorted)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Dict[str, int] = {}

    def add(self, code: str) -> None:
        code = code if prose_failure_stage(code) is not None else "unclassified"
        with self._lock:
            self._counts[code] = self._counts.get(code, 0) + 1

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(sorted(self._counts.items()))


def _process_slots() -> Optional[threading.BoundedSemaphore]:
    """The process's prose request slots, or None when NEUROGENESIS_LLM_PROSE_MAX_IN_FLIGHT is
    unset. Anything but a positive integer means ONE slot, warned: the setting exists so the model
    envelope can count this process, and a value it cannot read must not lift the cap."""
    global _PROCESS_SLOTS
    raw = (os.environ.get(PROSE_MAX_IN_FLIGHT_ENV) or "").strip()
    if not raw:
        return None
    with _PROCESS_SLOTS_LOCK:
        if _PROCESS_SLOTS is not None and _PROCESS_SLOTS[0] == raw:
            return _PROCESS_SLOTS[1]
        try:
            slots = int(raw)
        except ValueError:
            slots = 0
        if slots < 1:
            _warn(f"invalid {PROSE_MAX_IN_FLIGHT_ENV} {raw!r} (want a positive integer) — one "
                  "prose request at a time in this process")
            slots = 1
        _PROCESS_SLOTS = (raw, threading.BoundedSemaphore(slots))
        return _PROCESS_SLOTS[1]


@contextmanager
def _held_slot(slots: threading.BoundedSemaphore, deadline: Optional[Deadline]):
    """One process slot for one ATTEMPT. Waits no longer than the pass's budget; raises
    `DeadlineExceeded` when that runs out first, which `generate` reports as the budget it is
    (`timeout`), so the engram keeps its extractive prose."""
    wait = None if deadline is None else max(deadline.remaining(), 0.0)
    if not slots.acquire(timeout=wait):
        raise DeadlineExceeded("chat/completions: prose budget spent waiting for a slot "
                               f"({PROSE_MAX_IN_FLIGHT_ENV})")
    try:
        yield
    finally:
        slots.release()


def build_llm(model: Optional[str] = None, *,
              budget_seconds: Optional[float] = None,
              on_failure: Optional[Callable[[str], None]] = None,
              process_cap: bool = False) -> Optional[Callable[[str], str]]:
    """Return a ``generate(prompt) -> str`` hook onto the configured chat endpoint, or None when
    the layer is not configured. The slug is `model` else NEUROGENESIS_LLM_MODEL else
    DEFAULT_MODEL; the endpoint is NEUROGENESIS_LLM_ENDPOINT else DEFAULT_ENDPOINT.

    `budget_seconds` bounds the hook's whole LIFETIME of calls, starting when it is built: every
    attempt's socket timeout is capped at what remains, and a call made after it is spent returns
    "" without touching the network. `build_llm_summarizer_from_env` passes one because it builds a
    fresh hook per pass. Without a budget or timeout, a direct call can wait indefinitely.

    `process_cap=True` (engram prose) holds one of the process's
    NEUROGENESIS_LLM_PROSE_MAX_IN_FLIGHT slots per attempt. Every other caller is uncapped.

    An unset key disables generation. Specifying an endpoint without a key also logs a warning.

    The callable NEVER raises: on any transport/decode error it returns "", which the summarizer
    treats as no synthesis, so prose falls back to extractive. Each such "" -- and an empty answer
    to a successful call -- is also reported to `on_failure` as one bounded code (see
    `PROSE_FAILURE_STAGES`), when the caller passes one."""
    for legacy in ("NEUROGENESIS_LLM_AZURE_ENDPOINT", "NEUROGENESIS_LLM_AZURE_API_KEY"):
        if (os.environ.get(legacy) or "").strip():
            # Legacy settings must never enable a call or change the bearer token destination.
            _warn(f"{legacy} is set but IGNORED. Use {legacy.replace('_AZURE', '')} "
                  "for an OpenAI-compatible endpoint.")
    api_key = (os.environ.get("NEUROGENESIS_LLM_API_KEY")
               or os.environ.get("OPENROUTER_API_KEY") or "").strip()
    raw_endpoint = (os.environ.get("NEUROGENESIS_LLM_ENDPOINT") or "").strip()
    if not api_key:
        if raw_endpoint:
            _warn("NEUROGENESIS_LLM_ENDPOINT is set but no key is — set NEUROGENESIS_LLM_API_KEY "
                  "(or OPENROUTER_API_KEY); LLM prose layer disabled")
        return None                                  # not configured: extractive prose stands

    # Model requests send node text, which can include names, tools, file paths and errors.
    # Check consent only for configured calls. Without consent, prose stays extractive.
    if not external_model_allowed(override_env=OVERRIDE_ENV):
        warn_external_model_blocked("ng-engine prose layer", override_env=OVERRIDE_ENV,
                                    consequence="prose stays extractive (NG state is unchanged "
                                                "either way -- this layer is post-digest)")
        return None
    endpoint = _normalize_endpoint(raw_endpoint) or DEFAULT_ENDPOINT
    if not is_https(endpoint):
        # The bearer token rides in a request header: a mistyped http:// endpoint would put it on
        # the wire in cleartext. Refuse rather than downgrade — same discipline as every other
        # config gap here (never silently resolve to a behavior nobody chose).
        _warn(f"NEUROGENESIS_LLM_ENDPOINT must be https:// (got {endpoint!r}) — the bearer token "
              "would be sent in cleartext; LLM prose layer disabled")
        return None
    zdr = resolve_zdr(os.getenv("NEUROGENESIS_LLM_ZDR", "on"),
                      setting="NEUROGENESIS_LLM_ZDR")
    slug = model or os.environ.get("NEUROGENESIS_LLM_MODEL") or DEFAULT_MODEL
    # With no timeout set, only the pass budget (if supplied) bounds a request.
    timeout = resolve_timeout(os.environ.get("NEUROGENESIS_LLM_TIMEOUT"), default=None,
                              warn=lambda m: _warn(f"NEUROGENESIS_LLM_TIMEOUT: {m}"))
    # The same deadline covers requests and retry backoff.
    deadline = (None if budget_seconds is None
                else Deadline.after(budget_seconds, clock=time.monotonic))
    # An empty value selects the default.
    effort = ((os.environ.get("NEUROGENESIS_LLM_REASONING_EFFORT") or DEFAULT_REASONING_EFFORT)
              .strip().lower())
    if effort not in _REASONING_EFFORTS:
        _warn(f"invalid NEUROGENESIS_LLM_REASONING_EFFORT {effort!r} — using "
              f"{DEFAULT_REASONING_EFFORT!r}")
        effort = DEFAULT_REASONING_EFFORT
    if not takes_reasoning(slug):
        # The model takes no reasoning field (`chat_policy` sends none), so a configured effort
        # changes nothing it is asked. Recorded as "omit" so the prose cache key says so too.
        effort = "omit"
    # Optional hard output ceiling. UNSET BY DEFAULT, deliberately: on a reasoning model the
    # completion budget also pays for reasoning tokens, so a cap set too low returns empty or
    # truncated content — spending the tokens AND losing the prose. The knob
    # exists for operators who need a cost ceiling on a metered API more than they need the
    # prose; `reasoning_effort` remains the knob that actually governs spend. Nonsense values
    # are ignored (no cap) rather than guessed at, same discipline as every other gap here.
    max_tokens = None
    raw_max = (os.environ.get("NEUROGENESIS_LLM_MAX_TOKENS") or "").strip()
    if raw_max:
        try:
            parsed = int(raw_max)
        except ValueError:
            _warn(f"invalid NEUROGENESIS_LLM_MAX_TOKENS {raw_max!r} — sending no output cap")
        else:
            if parsed > 0:
                max_tokens = parsed
            else:
                _warn(f"NEUROGENESIS_LLM_MAX_TOKENS must be positive (got {parsed}) — "
                      "sending no output cap")
    # `mode="bearer"` selects BOTH the route (base + the operation, which is what OpenRouter and
    # every OpenAI-compatible gateway publish) and the `Authorization: Bearer` header below — one
    # value, so the path and the credential cannot be chosen independently and mismatched. That
    # coupling is why this is worth taking from the transport rather than formatting a URL here.
    # Default to two extra attempts, subject to the transport retry limit.
    retries = resolve_retries(os.environ.get("NEUROGENESIS_LLM_RETRIES"), default=2, warn=_warn)
    url = chat_completions_url(endpoint, mode="bearer")
    # Engram prose only (`process_cap`, from `build_llm_summarizer_from_env`, whose hook always has
    # a budget to bound the wait): NEUROGENESIS_LLM_PROSE_MAX_IN_FLIGHT must not throttle, or block
    # without a deadline, any other caller of this generator.
    slots = _process_slots() if process_cap else None
    budget_warned = False  # per hook, i.e. per pass: the next pass has a fresh budget

    def attempt_timeout() -> Optional[float]:
        """This attempt's socket timeout: the configured ceiling, capped at the budget's rest.
        Read per ATTEMPT, not per call, so a retry after a backoff sleep gets what is left. A spent
        budget raises `DeadlineExceeded`, which `retrying` never retries."""
        return timeout if deadline is None else deadline.attempt_timeout(timeout)

    def attempt(body: dict) -> dict:
        """One request. It holds a process slot (NEUROGENESIS_LLM_PROSE_MAX_IN_FLIGHT) only while
        it is on the wire, so the model envelope can count a process that folds many requests at
        once, and a retry waiting out its backoff or a Retry-After holds none."""
        with _held_slot(slots, deadline) if slots is not None else nullcontext():
            return _http_post_json(url, body, auth_header(api_key, mode="bearer"),
                                   attempt_timeout())

    def generate(prompt) -> str:
        global _failure_warned
        nonlocal budget_warned
        body = {
            "model": slug,
            # A str is one user message (v1-v4 and every other caller); a summarizer prompt (s1)
            # arrives as its own messages, a system message and the claims (`prompt_for`).
            "messages": ([{"role": "user", "content": prompt}] if isinstance(prompt, str)
                         else [dict(m) for m in prompt]),
            # Reasoning models reject `temperature`, so none is sent: there is no greedy decode on
            # this path.
        }
        body.update(chat_policy(endpoint, effort, zdr=zdr, model=slug))
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        try:
            # The shared transport handles transient failures and Retry-After.
            resp = retrying(lambda: attempt(body), retries=retries, warn=_warn,
                            label="chat/completions", deadline=deadline)
            choice = resp["choices"][0]
            content = (choice["message"]["content"] or "").strip()
        except DeadlineExceeded:      # before the catch-all: a spent budget is not a failed call
            with _WARN_LOCK:
                if not budget_warned:
                    _warn(f"prose budget of {budget_seconds:g}s spent — the rest of this pass "
                          "keeps extractive prose (NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS)")
                    budget_warned = True
            _report(on_failure, "timeout")
            return ""
        except Exception as exc:  # noqa: BLE001 — never raise; "" → no synthesis → extractive
            with _WARN_LOCK:
                if not _failure_warned:
                    # Loud once: a broken egress path/ACL otherwise degrades to extractive forever
                    # with no signal anywhere. An unknown model slug lands here too, as a 400 —
                    # the first thing to check, since OpenRouter slugs are namespaced
                    # `vendor/model`.
                    _warn(f"LLM call to {url!r} failed ({type(exc).__name__}: {exc}) — degrading "
                          f"to extractive prose (warned once per process)")
                    _failure_warned = True
            _report(on_failure, _request_failure_code(exc))
            return ""
        if not content:
            # A 200 with nothing in it. On a reasoning model `length` means the completion budget
            # went to reasoning (NEUROGENESIS_LLM_MAX_TOKENS set too low).
            finish = choice.get("finish_reason") if isinstance(choice, dict) else None
            _report(on_failure, "output_token_ceiling" if finish == "length" else "provider_incomplete")
        return content

    # What a cached summary must agree with before it is reused (`LlmSummarizer.prose_key`): the
    # same model, asked the same way. The endpoint, ZDR and timeouts change where and how the
    # request travels, not what the model is asked, so they are not part of it.
    generate.identity = {"model": slug, "reasoning_effort": effort}
    return generate


@dataclass
class _Mem:
    """Minimal engram-like carrier for the `.summarize()` contract (only `.summary` is read)."""
    summary: str = ""
    #: Set only by prompts v2/v3, and always "" under v4 (which removed the field). A CONDITIONAL
    #: open loop ("<trigger> -> <next action>").
    #: Deliberately not gated by entailment -- it describes what has NOT happened, so there is
    #: nothing to attest against. Render it as a suggestion, never as an established engram.
    prospective: str = ""
    #: "high" | "medium" | "low" | "". The model's SELF-REPORT, which is poorly calibrated and
    #: skews high; useful mainly cross-checked against the engine's own `quality_verdict`, where
    #: disagreement is the signal.
    confidence: str = ""


_CONFIDENCES = ("high", "medium", "low")

#: Guard against runaway output. Allow enough space for the prompt's 120-word limit
#: even when it includes long identifiers, paths and error messages.
PROSE_MAX_CHARS = 1000

#: The same guard for v2/v3's `prospective`, which the prompts ask for as a single conditional
#: clause. It is much smaller than PROSE_MAX_CHARS because it bounds a different thing, and it
#: goes through `_clip` for the same reason everything else does: a cut open loop must be
#: distinguishable from a model that stopped talking.
PROSPECTIVE_MAX_CHARS = 400

#: Warn at most once per pass when an envelope is missing. Reset between folds in
#: long-lived processes so subsequent failures are still visible.
_ENVELOPE_MISS_WARNED = False


def reset_envelope_miss_warning() -> None:
    """Re-arm the once-a-pass envelope-miss warning. Called at the top of a prose pass."""
    global _ENVELOPE_MISS_WARNED
    _ENVELOPE_MISS_WARNED = False


def _clip(text: str, limit: int = PROSE_MAX_CHARS) -> str:
    """Cap `text` at `limit` characters on a word boundary, marking the cut.

    A mid-word slice is indistinguishable from a model that simply stopped talking, which is how
    this truncation stayed invisible. Mirrors `synthesize.compose_summary`, so a cut summary reads
    the same whichever half of the prose layer produced it."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip() + " \u2026"


def _loads_object(text: str) -> Optional[dict]:
    """`json.loads` restricted to objects. `strict=False` admits the raw newlines a model puts
    inside a JSON string, which are invalid JSON but do not change what it said."""
    try:
        payload = json.loads(text, strict=False)
    except (ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _parse_prose_json(raw: str) -> Optional[dict]:
    """The v2 envelope, or None if the model did not produce one. Tolerates the ```json fencing
    the prompt forbids but models emit anyway -- refusing it would discard a correct answer over
    formatting -- plus a preamble or trailing commentary around the object. Each of those is a
    formatting slip on an otherwise correct answer, and what the strict parser did with one was
    drop the answer to the truncated-first-line fallback."""
    source = raw.strip()
    text = source
    if text.startswith("```"):
        text = text.split("\n", 1)[-1] if "\n" in text else ""
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    payload = _loads_object(text)
    if payload is not None:
        return payload

    # A model that wrapped the object in prose ("Here is the memory: {...}"). Scan the ORIGINAL,
    # not the de-fenced `text`: a fence with no newline in it empties `text` above, and that shape
    # would otherwise reach the fallback with the whole fenced line as its candidate.
    start, end = source.find("{"), source.rfind("}")
    if start == -1 or end <= start:
        return None
    payload = _loads_object(source[start:end + 1])
    # THE SALVAGE MUST PROVE IT FOUND THE ENVELOPE. Members are agent-trajectory text, so a
    # bare-prose reply that quotes a tool payload -- `... saw {"error": "timeout"} and retried` --
    # is ordinary, and accepting that dict would make `fields is None` false, skip the fallback,
    # and resolve `insight` to "": the engram loses its prose entirely, which is strictly worse
    # than the truncation this change set out to fix. A parse with no `insight` key is not the
    # envelope, so it stays a miss and the fallback runs.
    return payload if payload is not None and "insight" in payload else None


#: Openings that mark a first line as SYNTAX or a lead-in, never a statement: a JSON object or
#: array, a code fence, a tag (`<think>`).
_NOT_PROSE_OPENINGS = ("{", "[", "```", "<")
#: A model declining the task. Its first line is fluent, grounded in nothing, and reads as a
#: statement ABOUT the engram once stored as its summary.
_REFUSAL = re.compile(r"^\W*(?:i['’]?m sorry|i am sorry|sorry|i can(?:no|['’])t|"
                      r"i['’]?m unable|i am unable|as an ai)\b", re.IGNORECASE)
#: Fewer words than this is a label or a fragment, not a consolidated statement.
_FALLBACK_MIN_WORDS = 3


def _fallback_insight(raw: str) -> str:
    """The first line of a reply that carried no usable envelope, or "" when it is not prose.

    This fallback exists for a model that ANSWERED in prose and ignored the envelope. The
    lexical gate used to be its only filter, and with the gate off by default whatever
    the first line was became the engram's summary: measured, a fenced envelope with an unescaped
    quote stored "```json", a pretty-printed one stored "{", a truncated one stored its own JSON
    fragment, a preamble stored "Here is the memory you asked for:", and a refusal stored itself
    -- each served as `prose_source="llm"`. None of those is a synthesis, so each is a miss
    (extractive prose stands), which is also what the gate did with them. This is a check of
    FORM, not of faithfulness: it cannot reject a fluent fabrication, and does not try.

    A reply that mentions the `insight` wire key attempted the envelope and it did not parse
    (`_parse_prose_json` already salvaged what it could), so no line of it is a statement."""
    if '"insight"' in raw:
        return ""
    line = raw.split("\n", 1)[0].strip()
    if (line.startswith(_NOT_PROSE_OPENINGS) or line.endswith(":") or _REFUSAL.match(line)
            or len(_TOKEN.findall(line)) < _FALLBACK_MIN_WORDS):
        return ""
    return _clip(line)


#: A sentence end: terminal punctuation, optionally closed by a quote or bracket, before a space.
_SENTENCE_END = re.compile(r"[.!?][\"'”)\]]*(?=\s)")


def _end_at_sentence(text: str, limit: int = PROSE_MAX_CHARS) -> str:
    """`text` within `limit` characters, ended at the last complete sentence that fits.

    A complete sentence is preferable to a marked cut. If no sentence ends in the
    second half of the window, fall back to `_clip` at a word boundary."""
    text = text.strip()
    if len(text) <= limit:
        return text
    # One character past the limit, so a sentence ending exactly at it still sees its space.
    ends = [m.end() for m in _SENTENCE_END.finditer(text[: limit + 1])]
    if ends and ends[-1] >= limit // 2:
        return text[: ends[-1]]
    return _clip(text, limit)


def _summary_insight(raw: str) -> str:
    """A summarizer's answer (prompt s1) as the memory, or "" when it is not one.

    The answer IS the memory, in plain prose; lines are joined. An answer that came back as v4's
    envelope anyway keeps its `insight`. Anything that does not read as a statement -- syntax, a
    lead-in ending in a colon, a refusal, a fragment -- is refused, by the same rules
    `_fallback_insight` applies to a first line. A memory over PROSE_MAX_CHARS ends at its last
    complete sentence (`_end_at_sentence`)."""
    fields = _parse_prose_json(raw)
    text = " ".join((str(fields.get("insight") or "") if fields else raw).split())
    if (not text or text.startswith(_NOT_PROSE_OPENINGS) or text.endswith(":")
            or _REFUSAL.match(text) or len(_TOKEN.findall(text)) < _FALLBACK_MIN_WORDS):
        return ""
    return _end_at_sentence(text)


def _iso_min(value) -> str:
    """An ISO timestamp trimmed to minutes, normalized to UTC whenever the offset is known.

    Seconds and microseconds are noise in a prompt and cost tokens on every one of potentially
    hundreds of member lines. The offset is NOT noise, and trimming to `s[:16]` used to drop it:
    `13:00+04:00` and `09:00+00:00` are the SAME instant and rendered as two times four hours
    apart -- next to elapsed offsets computed from the real datetimes, which were right. One
    rendered frame for every stamp, so the column the model reads and the offsets beside it agree.

    A naive stamp has no offset to normalize and is rendered as-is; a UTC-normalized one is marked
    `Z` so a mixed corpus does not present the two as interchangeable.
    """
    t = _parse_iso(value)
    if t is not None and getattr(t, "tzinfo", None) is not None:
        try:
            return t.astimezone(timezone.utc).isoformat()[:16] + "Z"
        except (OverflowError, OSError, ValueError):
            pass                             # unrepresentable instant -- fall through to raw text
    s = value.isoformat() if hasattr(value, "isoformat") else str(value or "")
    return s[:16] if len(s) >= 16 else s


def _parse_iso(value):
    """Best-effort ISO -> datetime, or None. Never raises: a member with an unparseable timestamp
    must cost that member its relative offset, not the whole prompt."""
    if hasattr(value, "isoformat"):
        return value
    try:
        return datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def _fmt_span(seconds: float) -> str:
    """A duration a model can read without arithmetic: "3h 12m", "12d 7h", "<1m".

    Exactly zero is "0m", not "<1m": the earliest note's own offset is zero by definition, and
    "+<1m" there reads as "shortly after itself"."""
    seconds = max(0.0, float(seconds))
    if seconds == 0:
        return "0m"
    d, rem = divmod(int(seconds), 86400)
    h, rem = divmod(rem, 3600)
    m = rem // 60
    if d:
        return f"{d}d {h}h" if h else f"{d}d"
    if h:
        return f"{h}h {m}m" if m else f"{h}h"
    return f"{m}m" if m else "<1m"


def _temporal_lines(cluster, members: List) -> List[str]:
    """The engram's TIME, rendered explicitly.

    v2 gave the model per-note ISO stamps and nothing else -- no birth, no span, no reinforcement
    history -- then asked `episodic` to "state what happened in chronological order, using the
    timestamps" and `prospective` to find unresolved threads. Both are temporal judgements made
    from raw stamps with no frame of reference, which means the model has to do date arithmetic
    across up to hundreds of lines to answer "how long did this take" or "is this still recent".
    That is exactly the reasoning the measured sweep found weakest, and it is avoidable: NG
    already knows all of it.

    `born_t` and `strength_history` come off the Engram; the span comes off the members. `t_now`
    is deliberately NOT used -- it is not reachable from this call site (`summarize` receives only
    the cluster), and the last reinforcement below is the better anchor anyway: it says when this
    engram was last touched, not when the job happened to run."""
    lines: List[str] = []
    born = getattr(cluster, "born_t", None)
    if born is not None:
        lines.append(f"  born: {_iso_min(born)}")

    parsed = [t for t in (_parse_iso(getattr(o, "timestamp", "")) for o in members) if t]
    raw = sorted(_iso_min(getattr(o, "timestamp", "")) for o in members
                 if getattr(o, "timestamp", ""))
    lo = hi = None
    mixed_frames = False
    try:
        if parsed:
            lo, hi = min(parsed), max(parsed)
    except TypeError:
        # NAIVE and AWARE stamps in one engram have no common ordering, and `min` raises BEFORE any
        # subtraction — so the guard has to be here, not around the arithmetic. Real corpora mix
        # them (one source stamps UTC, another local-naive), and losing the whole block to that
        # would be a worse outcome than losing the duration. (Two AWARE stamps at different
        # offsets are perfectly orderable and never reach here — `_iso_min` renders both in UTC.)
        lo = hi = None
        mixed_frames = True

    if mixed_frames:
        # No duration, and no "single point in time" either. With two frames in play, stamps that
        # RENDER identically can be hours apart, so asserting simultaneity would be a claim the
        # data does not support. State the ends and say WHY the elapsed time is missing, so the
        # model does not fill the gap itself.
        distinct = len(raw) >= 2 and raw[0] != raw[-1]
        ends = f"{raw[0]} -> {raw[-1]}" if distinct else (raw[0] if raw else "")
        lines.append(f"  member span: {ends}  (mixed time zones; elapsed time unknown)"
                     if ends else "  member span: unknown (mixed time zones)")
    elif lo is not None and lo == hi:
        # Every member shares one stamp. Reporting "08:32 -> 08:32 (0m)" invites a sentence about
        # how fast something was; there is no duration here to describe.
        lines.append(f"  member span: {_iso_min(lo)} (single point in time)")
    elif lo is not None:
        lines.append(f"  member span: {_iso_min(lo)} -> {_iso_min(hi)}"
                     f"  ({_fmt_span((hi - lo).total_seconds())})")
    elif len(raw) >= 2 and raw[0] != raw[-1]:
        # No stamp parsed as a datetime at all — these are opaque strings. ISO-8601 sorts lexically,
        # so IF they are ISO the ends are right and worth stating; no duration either way.
        lines.append(f"  member span: {raw[0]} -> {raw[-1]}")
    elif raw:
        lines.append(f"  member span: {raw[0]} (single point in time)")

    history = getattr(cluster, "strength_history", None) or []
    if len(history) >= 2:
        # When it was last reinforced, and how many times -- the difference between an engram that
        # formed once and one the corpus keeps returning to. Entries are (iso, strength).
        lines.append(f"  reinforced: {len(history)}x, last at {_iso_min(history[-1][0])}")
    return lines


def _engram_block(cluster, cls: str, members: List, all_members: Optional[List] = None) -> str:
    """The engine's own analysis, rendered for the prompt.

    `members` is what the prompt SHOWS; `all_members` is what the engram actually HAS, and they
    differ only when a `max_members` cap truncated the bullets. Every engram-level attribute here
    describes the whole engram: `born` and `reinforced` always did (they come off the Engram), and
    the span and the count now do too. They used to be derived from the truncated list while
    `born`/`reinforced` were not, so a capped prompt reported a narrower span than the engram's
    own -- biased early, because core-first truncation then orders the rest by timestamp -- and
    presented it as the ENGINE's analysis. The count says `N of M` when it is a subset, so the
    model is never told an 85-member engram has 12.

    `getattr` throughout because this same summarizer serves SKILLS and ROLES, which pass a
    plain `Cluster` with none of these fields -- a hard attribute access here would break two
    callers that have nothing to do with engrams.
    """
    whole = all_members if all_members is not None else members
    shown = (f"{len(members)} of {len(whole)} shown" if len(members) < len(whole)
             else f"{len(whole)}")
    lines = [f"  class: {cls}        members: {shown}"]
    status = getattr(cluster, "status", "")
    if status:
        lines[0] += f"        status: {status}"
    core = getattr(cluster, "core_id", "")
    if core:
        lines.append(f"  core note: {core}")
    lines.extend(_temporal_lines(cluster, whole))
    strength = getattr(cluster, "strength", None)
    if strength is not None:
        lines.append(f"  strength: {float(strength):.3f} (peak "
                     f"{float(getattr(cluster, 'peak_strength', strength)):.3f})   "
                     f"permeability: {float(getattr(cluster, 'permeability', 0.0)):.3f}")
    # The highest-value field, and the one v1 could not use: the engine ALREADY detected that
    # members disagree. Without it the model smooths a real conflict into one confident
    # sentence -- an engram-quality bug it cannot avoid, because it was never told.
    if getattr(cluster, "contradiction", False):
        reason = getattr(cluster, "contradiction_reason", "") or "members disagree"
        split = getattr(cluster, "contradiction_split", None) or []
        positions = "; ".join(", ".join(map(str, g)) for g in split if g)
        lines.append(f"  CONFLICT DETECTED: {reason}"
                     + (f"; positions: {positions}" if positions else ""))
    return "\n".join(lines)


def _core_then_time(core_id: str) -> Callable:
    """The order every prompt shows members in: the core note first, then chronological."""
    def key(o):
        return (0 if getattr(o, "observation_id", "") == core_id else 1,
                str(getattr(o, "timestamp", "") or ""))
    return key


def _annotated_bullets(members: List, core_id: str) -> str:
    """Core note first, then chronological.

    Core-first because with tens of members the model otherwise cannot tell the centre from an
    outlier. Chronological after that because `episodic` and `procedural` both depend on order --
    "attempt then fix" is only legible in sequence. (Salience order would be better still, but
    per-node heat is not reachable at this call site; see `cli._prose_context`.)
    """
    sort_key = _core_then_time(core_id)
    stamps = [s for s in (_parse_iso(getattr(o, "timestamp", "")) for o in members) if s]
    try:
        base = min(stamps) if stamps else None
    except TypeError:                        # mixed naive/aware stamps -- no common origin
        base = None

    out = []
    for o in sorted(members, key=sort_key):
        frame = getattr(o, "metadata", None) or {}
        tags = [str(frame.get("class") or "")]
        tools = frame.get("tools") or []
        if tools:
            tags.append(",".join(map(str, tools)))
        if frame.get("terminal_state"):
            tags.append(str(frame["terminal_state"]))
        tag = " | ".join(t for t in tags if t)
        ts = _iso_min(getattr(o, "timestamp", ""))
        # A relative offset alongside the absolute stamp. The absolute one anchors the claim; the
        # offset makes ELAPSED TIME and gaps legible without the model subtracting datetimes across
        # every line -- "+0m / +4h / +6d 2h" reads as a sequence, a column of ISO stamps does not.
        when = ts
        if base is not None:
            at = _parse_iso(getattr(o, "timestamp", ""))
            if at is not None:
                try:
                    when = f"{ts} (+{_fmt_span((at - base).total_seconds())})"
                except TypeError:
                    pass                     # mixed naive/aware -- the absolute stamp still stands
        marker = "* " if getattr(o, "observation_id", "") == core_id else "- "
        out.append(f"{marker}[{tag}] {when} -- {o.text}" if tag or when else f"{marker}{o.text}")
    return "\n".join(out)


#: `LlmSummarizer.reuse_jaccard`'s default: an engram keeps its summary while it still shares 80%
#: of the members the summary was written from. One claim joining or leaving a 20-claim engram is
#: 0.95; two joining and two leaving is 0.82; a half split is 0.5.
PROSE_REUSE_JACCARD = 0.8


def _member_fingerprint(o) -> str:
    """One member as the prose prompt shows it (text, time, frame tags), as 16 hex of sha256."""
    shown = json.dumps([o.text, str(getattr(o, "timestamp", "") or ""),
                        getattr(o, "metadata", None) or {}], sort_keys=True, default=str)
    return hashlib.sha256(shown.encode()).hexdigest()[:16]


def _sha256_json(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"))
                          .encode()).hexdigest()


@dataclass
class LlmSummarizer:
    """The summarizer contract NG's LLM refiners expect (`skills.llm_skill_prose`,
    `skills.refine_with_llm`, `agents.refine_role_with_llm`): a `generate` callable, an optional
    `gate`, entail/contradict thresholds, a settable `current_class`, and
    `summarize(cluster, obs_by_id, emb_by_id)` returning an object with `.summary`. Backed by the
    configured LLM; degrades to no synthesis (empty summary → the refiner keeps the structural text)
    on any failure, or when an opt-in gate rejects.

    `gate=None` (the DEFAULT) keeps any non-empty insight. The lexical gate that used to be the
    default rejected faithful syntheses -- an imperative "stop X" or a "without errors" in ONE member
    vetoed every summary naming X or errors, and an engram whose members genuinely conflict could
    never be summarized at all -- while admitting fabricated links between notes and invented
    numbers, which it cannot tokenize. To opt in, pass a gate WITH its floor, as
    `_build_gate` pairs them: `gate=LexicalEntailment()` (the 0.15 default floor fits it), or
    `gate=hf_nli(), entail_threshold=0.5` -- the default 0.15 is the lexical floor, and against a
    learned entailment probability it admits nearly anything."""
    generate: Callable[[str], str]
    gate: Optional[EntailmentGate] = None
    entail_threshold: float = 0.15          # lexical floor; read only when a gate is set
    contradict_threshold: float = 0.5
    current_class: str = "semantic"
    prompt_version: str = DEFAULT_PROSE_VERSION
    #: `None` (the DEFAULT) means EVERY member. An engram is a consolidation of its members, so
    #: summarizing a truncated subset silently answers a different question than the one asked --
    #: v1's cap of 12 meant a real 85-member engram was synthesized from 14% of itself, and
    #: nothing in the output said so. The cap therefore had to stop being the default.
    #:
    #: A cap remains available (`max_members=60`, or NEUROGENESIS_LLM_PROSE_MAX_MEMBERS) for the
    #: cases where it is the right trade: a small-context model, or a cost ceiling on a sweep
    #: where members x engrams x sweeps is the term that bites. When set, members are taken
    #: core-first, so a truncated prompt still sees the centre rather than an arbitrary slice.
    #:
    #: The risk of no cap is a context-window overflow on a very large engram. That fails LOUDLY
    #: enough: the provider rejects the request, `generate` returns "" (see `build_llm`), and the
    #: engram keeps its deterministic extractive prose behind the once-per-process warning --
    #: degraded, never wrong. Set a cap if you would rather have partial prose than none.
    max_members: Optional[int] = None
    #: How many engram prose requests a pass keeps in flight (NEUROGENESIS_LLM_PROSE_CONCURRENCY).
    #: Read by `application._maybe_refine_prose`, which sends only `generate` to worker threads
    #: (`generate_many`). `summarize` itself stays one request at a time.
    concurrency: int = 1
    #: Told why an ANSWER was unusable (`interpret`), as one bounded code. `generate`'s
    #: own failures are reported by the hook `build_llm` was given; `interpret` reports only an
    #: answer that arrived, so one failed request is never counted twice. Not part of `prose_key`:
    #: it observes the prose, it does not shape it.
    on_failure: Optional[Callable[[str], None]] = field(default=None, repr=False, compare=False)
    #: How much of a summary's members an engram must still share, as the Jaccard overlap of their
    #: content fingerprints (`prose_basis`), to keep that summary when its key moved. A minor
    #: membership change is no reason to ask again. The overlap is measured against the members
    #: the summary was WRITTEN from, never the last pass's, so small changes that add up still
    #: lead to a new summary. Above 0.5, two disjoint engrams can never both match one summary.
    reuse_jaccard: float = PROSE_REUSE_JACCARD

    def summarize(self, cluster, obs_by_id: Dict, emb_by_id: Optional[Dict] = None) -> _Mem:
        """Prompt, ask, interpret: `prompt_for`, then `generate`, then `interpret`."""
        built = self.prompt_for(cluster, obs_by_id, emb_by_id)
        if built is None:
            return _Mem("")
        prompt, texts = built
        return self.interpret(self.generate(prompt), texts)

    def prose_key(self, cluster, obs_by_id: Dict, cls: Optional[str] = None) -> str:
        """What this engram's prose would be written FROM, as a sha256. A pass reuses
        the summary an earlier pass wrote under the same key instead of asking again.

        It covers what the prompt shows of the engram's CONTENT: each member's id, text, time and
        frame tags; the core; the class, status and conflict; and how the model is asked (prompt
        version and template text, model, reasoning effort, member cap, gate). It leaves out
        strength, permeability and the reinforcement history, which the prompt also prints but
        which move on every pass, and the engram id, which a rebuild re-mints. A summary describes
        what the members say, so a stronger engram with the same members keeps its prose."""
        cls = self.current_class if cls is None else cls
        members = [[m, _member_fingerprint(o)] for m in cluster.member_ids
                   if (o := obs_by_id.get(m)) is not None and getattr(o, "text", "")]
        payload = {
            "v": PROSE_KEY_VERSION, "members": sorted(members),
            "core_id": getattr(cluster, "core_id", ""), "class": cls,
            "status": getattr(cluster, "status", ""),
            "contradiction": bool(getattr(cluster, "contradiction", False)),
            "contradiction_reason": getattr(cluster, "contradiction_reason", "") or "",
            "contradiction_split": sorted(sorted(map(str, g)) for g in
                                          (getattr(cluster, "contradiction_split", None) or [])),
            **self._asked_how(),
        }
        return _sha256_json(payload)

    def prose_basis(self, cluster, obs_by_id: Dict) -> dict:
        """What a summary written for this engram now would be written FROM, kept beside it so a
        later pass can tell a minor membership change from a different engram:
        `{"ask": sha256, "members": [fingerprint, ...]}`.

        `ask` hashes how the model is asked (the part of `prose_key` that is not the engram), so a
        new model or prompt still rewrites every summary. `members` is each member's content
        fingerprint, the one `prose_key` hashes beside its id, sorted and without duplicates. The
        id is left out: a claim re-minted with the same text, time and tags says what it said.
        `prepare_prose` reuses a summary whose basis has the same `ask` and members overlapping
        this engram's by `reuse_jaccard`."""
        members = sorted({_member_fingerprint(o) for m in cluster.member_ids
                          if (o := obs_by_id.get(m)) is not None and getattr(o, "text", "")})
        return {"ask": _sha256_json({"v": PROSE_KEY_VERSION, **self._asked_how()}),
                "members": members}

    def _asked_how(self) -> dict:
        """How the model is asked: prompt version and template text, model, reasoning effort,
        member cap, gate. Part of both `prose_key` and `prose_basis`."""
        identity = getattr(self.generate, "identity", None) or {}
        gate = None if self.gate is None else [
            getattr(self.gate, "__name__", type(self.gate).__name__),
            self.entail_threshold, self.contradict_threshold]
        return {
            "prompt": [self.prompt_version,
                       hashlib.sha256(get_prose_prompt(self.prompt_version).encode()).hexdigest()],
            "model": identity.get("model"), "reasoning_effort": identity.get("reasoning_effort"),
            "max_members": self.max_members, "gate": gate,
        }

    def prompt_for(self, cluster, obs_by_id: Dict, emb_by_id: Optional[Dict] = None,
                   cls: Optional[str] = None) -> Optional[Tuple[object, List[str]]]:
        """The prompt for `cluster` and the member texts it shows, or None when no member has
        text. The prompt is a string, or for a summarizer version (s1) the request's messages,
        which `build_llm`'s `generate` sends as they are. `cls` names the memory class; None
        means `current_class`. A caller preparing many prompts passes it rather than setting the
        shared attribute."""
        cls = self.current_class if cls is None else cls
        all_members = [obs_by_id[m] for m in cluster.member_ids if m in obs_by_id]
        all_members = [o for o in all_members if getattr(o, "text", "")]
        members = all_members
        if self.max_members is not None:
            # Core-first BEFORE truncating: a cap that dropped the core note would remove the one
            # member the prompt tells the model to weight most.
            core_id = getattr(cluster, "core_id", "")
            members = sorted(members, key=lambda o: (
                0 if getattr(o, "observation_id", "") == core_id else 1,
                str(getattr(o, "timestamp", "") or "")))[:self.max_members]
        if not members:
            return None
        texts = [o.text for o in members]

        if self.prompt_version in SUMMARIZER_VERSIONS:
            # Keep the claims in core-first, then chronological order. Omit all
            # structural metadata to keep node IDs and scores out of the summary.
            core_id = getattr(cluster, "core_id", "")
            claims = "\n".join(f"- {o.text}" for o in sorted(members, key=_core_then_time(core_id)))
            return [{"role": "system", "content": get_prose_prompt(self.prompt_version)},
                    {"role": "user", "content": claims}], texts

        if self.prompt_version == "v1":
            prompt = get_prose_prompt("v1").format(
                cls=cls, bullets="\n".join(f"- {t}" for t in texts))
        else:
            # The block describes the WHOLE engram, the bullets only what fits -- and it says which
            # is which. Attesting `texts` (the shown members) is deliberate: the gate can only check
            # the insight against evidence the model was actually given.
            prompt = get_prose_prompt(self.prompt_version).format(
                engram_block=_engram_block(cluster, cls, members, all_members),
                bullets=_annotated_bullets(members, getattr(cluster, "core_id", "")))
        return prompt, texts

    def interpret(self, raw: str, texts: List[str]) -> _Mem:
        """The model's answer to a `prompt_for` prompt, parsed and (when a gate is set) attested
        against `texts`. An empty or unusable answer is `_Mem("")`: keep the extractive prose."""
        raw = (raw or "").strip()
        if not raw:
            return _Mem("")
        if self.prompt_version in SUMMARIZER_VERSIONS:
            insight = _summary_insight(raw)
            if not insight:
                _report(self.on_failure, "validation_rejected")
                return _Mem("")
            # No confidence: a summarizer is not asked for a self-report, and none is invented.
            return self._gated(insight, texts, _Mem(""))
        if self.prompt_version == "v1":
            line = _fallback_insight(raw)
            if not line:
                _report(self.on_failure, "validation_rejected")
                return _Mem("")
            return self._gated(line, texts, _Mem(""))

        fields = _parse_prose_json(raw)
        if fields is None:
            # A frontier model that ignored the envelope. Treat the first line as the insight
            # rather than losing a usable answer -- when that line reads as a statement at all
            # (`_fallback_insight`) -- but never salvage `prospective` from unstructured output:
            # an ungrounded field parsed out of prose is a guess about a guess, and it reads as a
            # commitment. (v4 does not ask for one at all.)
            global _ENVELOPE_MISS_WARNED
            if not _ENVELOPE_MISS_WARNED:
                _ENVELOPE_MISS_WARNED = True
                _warn(f"model returned no JSON envelope for prompt {self.prompt_version} -- using "
                      "the first line as the insight, at low confidence, when it reads as prose. "
                      "Repeated misses mean the model is ignoring the output contract; check "
                      "NEUROGENESIS_LLM_MODEL.")
            line = _fallback_insight(raw)
            if not line:
                _report(self.on_failure, "no_json_object")
                return _Mem("")
            return self._gated(line, texts, _Mem(""), confidence="low")

        # `insight` is the wire key in every structured version, v4 included -- it names the field
        # in the JSON envelope, not anything a reader sees. Renderers show the statement bare.
        insight = _clip(str(fields.get("insight") or ""))
        if not insight:
            _report(self.on_failure, "validation_rejected")
            return _Mem("")
        confidence = str(fields.get("confidence") or "").strip().lower()
        if confidence not in _CONFIDENCES:
            confidence = "low"          # an unparseable self-report is not a high-confidence one
        # v4 REMOVED `prospective`, and a model answering an older prompt's shape must not smuggle
        # it back: the two fields are grounded differently -- the statement is attested against
        # member text, an open loop states what has NOT happened and cannot be attested at all --
        # and presenting them side by side asked every reader to hold that distinction unaided.
        # v2/v3 stay resolvable and keep the field, so an engram rendered under them is unchanged.
        prospective = ("" if self.prompt_version not in _PROSPECTIVE_VERSIONS
                       else _clip(str(fields.get("prospective") or ""), PROSPECTIVE_MAX_CHARS))
        return self._gated(insight, texts, _Mem(""),
                           prospective=prospective, confidence=confidence)

    def _gated(self, candidate: str, texts: List[str], on_reject: _Mem, **extra) -> _Mem:
        if self.gate is None:
            return _Mem(candidate, **extra)
        entail, contradict = self.gate(candidate, texts)
        if entail >= self.entail_threshold and contradict < self.contradict_threshold:
            return _Mem(candidate, **extra)
        _report(self.on_failure, "validation_rejected")
        return on_reject


#: Bump when a prompt's RENDERING changes in a way its template text does not show (`_engram_block`,
#: `_annotated_bullets`, `_temporal_lines`), so summaries written from the old rendering stop
#: matching `LlmSummarizer.prose_key`. A template edit needs no bump: the key hashes the template.
PROSE_KEY_VERSION = 1


#: The most prose requests one pass may keep in flight, whatever NEUROGENESIS_LLM_PROSE_CONCURRENCY
#: asks for. Concurrency buys wall time against a fixed budget; past a handful it mostly buys 429s,
#: which the transport then retries inside that same budget.
MAX_PROSE_CONCURRENCY = 16


def generate_many(generate: Callable[[str], str], prompts: Sequence[str], *,
                  concurrency: int = 1, order: Optional[Sequence[int]] = None,
                  on_answer: Optional[Callable[[int, str], None]] = None) -> List[str]:
    """`generate` over `prompts`, answers returned in PROMPT order. Requests START in `order` (a
    permutation of the prompt indices; default first to last), at most `concurrency` at a time.
    The order matters only when the pass's prose budget runs out: the requests that never started
    return "", so the prompts at the end of `order` are the ones that stay extractive.

    `on_answer(i, answer)` is called once per prompt as soon as ITS request finishes,
    always on the calling thread, so a caller can store one engram's prose while the rest are
    still in flight. It must not raise: if it does, requests not yet started are cancelled and
    the exception propagates once the ones in flight finish.

    A request that raises answers "" without disturbing the others. `generate` from `build_llm`
    never raises; a test double might. Concurrency 1 runs on the calling thread, one request at
    a time, which is exactly how a pass ran before this existed."""
    order = list(range(len(prompts))) if order is None else list(order)
    if sorted(order) != list(range(len(prompts))):
        raise ValueError("order must be a permutation of the prompt indices")
    answers = [""] * len(prompts)

    def ask(i: int) -> None:
        try:
            answers[i] = generate(prompts[i]) or ""
        except Exception:                                 # noqa: BLE001 — one engram, not the pass
            answers[i] = ""

    workers = max(1, min(int(concurrency), MAX_PROSE_CONCURRENCY, len(prompts)))
    if workers == 1:
        for i in order:
            ask(i)
            if on_answer is not None:
                on_answer(i, answers[i])
        return answers
    # The executor's queue is FIFO, so requests start in `order`. Every request is bounded by the
    # pass budget (`build_llm`'s deadline caps each attempt's socket timeout), so leaving the
    # `with` block waits at most until that deadline.
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ng-prose") as pool:
        futures = {pool.submit(ask, i): i for i in order}
        try:
            for future in as_completed(futures):
                future.result()
                if on_answer is not None:
                    on_answer(futures[future], answers[futures[future]])
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return answers


_GATE_OFF = ("", "off", "none")

#: One pass’s prose budget, in seconds, when NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS is unset.
DEFAULT_PROSE_BUDGET_SECONDS = 1800.0

#: The engram prose layer's own switch. OFF by default: a fold then finds the claim
#: clusters and keeps each engram's extractive summary, with no model call. `on` lets the layer
#: run when `build_llm` can also build a generator (a key, and external-model consent).
PROSE_ENV = "NEUROGENESIS_LLM_PROSE"


def prose_enabled() -> bool:
    """NEUROGENESIS_LLM_PROSE: `on` enables the engram prose layer; unset, blank or `off` leave it
    off, silently, since off is the default. Anything else warns and stays off: a typo must not
    turn on a metered call per engram that nobody asked for."""
    raw = (os.environ.get(PROSE_ENV) or "").strip().lower()
    if raw in ("", "off"):
        return False
    if raw == "on":
        return True
    _warn(f"invalid {PROSE_ENV} {raw!r} (want on or off) — engram prose stays off")
    return False


def _build_gate(kind: str) -> Optional[Tuple[Optional[EntailmentGate], float]]:
    """Return (gate, entail_threshold), gate None meaning ungated -- or None when a gate was ASKED
    FOR and cannot be honored, which disables the prose layer.

    "off" (the default) is ungated. "lexical" is the dependency-free heuristic. "nli" loads the
    cross-encoder. An operator who sets a gate is asking for a safety control, so one that cannot
    be built fails CLOSED: `nli` with transformers/torch or the model missing, or a value this does
    not recognize (a typo, `on`, `true`), warns and turns the layer off -- extractive prose stands,
    the same fallback as for other configuration errors."""
    if kind in _GATE_OFF:
        return None, 0.0
    if kind == "lexical":
        return LexicalEntailment(), 0.15
    if kind == "nli":
        try:
            return hf_nli(), 0.5                     # learned gate: a higher entail floor is meaningful
        except Exception as exc:                     # noqa: BLE001 — model/deps missing
            _warn(f"NEUROGENESIS_LLM_GATE=nli unavailable ({type(exc).__name__}: {exc}) — "
                  "LLM prose layer disabled rather than run ungated")
            return None
    _warn(f"unknown NEUROGENESIS_LLM_GATE {kind!r} (want off, lexical or nli) — LLM prose layer "
          "disabled rather than guess which gate was meant")
    return None


def build_llm_summarizer_from_env(*, on_failure: Optional[Callable[[str], None]] = None
                                  ) -> Optional[LlmSummarizer]:
    """Return an LlmSummarizer iff `NEUROGENESIS_LLM_PROSE=on`, the LLM key is
    configured and yields a generator, and any gate asked for can be built. Otherwise None — the
    deterministic extractive prose stands. The model is `NEUROGENESIS_LLM_MODEL`, else
    `DEFAULT_PROSE_MODEL` (ScaleDown). The gate is chosen by `NEUROGENESIS_LLM_GATE` (default
    "off"); the member cap by `NEUROGENESIS_LLM_PROSE_MAX_MEMBERS` (default UNSET = every member);
    the pass's prose budget by `NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS` (default
    `DEFAULT_PROSE_BUDGET_SECONDS`).

    The switch is read first, so a deployment that leaves prose off builds no generator and logs
    no consent warning about egress it was never going to make.

    Called once per pass (`application.prepare_prose`), so each pass gets a fresh budget.
    `on_failure` receives a bounded failure code for each failed request or response."""
    if not prose_enabled():
        return None
    budget = resolve_timeout(os.environ.get("NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS"),
                             default=DEFAULT_PROSE_BUDGET_SECONDS,
                             warn=lambda m: _warn(f"NEUROGENESIS_LLM_PROSE_BUDGET_SECONDS: {m}"))
    # A blank setting selects the default prose model.
    gen = build_llm((os.environ.get("NEUROGENESIS_LLM_MODEL") or "").strip() or DEFAULT_PROSE_MODEL,
                    budget_seconds=budget, on_failure=on_failure, process_cap=True)
    if gen is None:
        return None
    built = _build_gate((os.environ.get("NEUROGENESIS_LLM_GATE") or "off").strip().lower())
    if built is None:
        return None
    gate, et = built
    # Only a positive integer sets a cap.
    cap = None
    raw_cap = (os.environ.get("NEUROGENESIS_LLM_PROSE_MAX_MEMBERS") or "").strip()
    if raw_cap:
        try:
            parsed = int(raw_cap)
        except ValueError:
            _warn(f"invalid NEUROGENESIS_LLM_PROSE_MAX_MEMBERS {raw_cap!r} — using every member")
        else:
            if parsed > 0:
                cap = parsed
            else:
                _warn(f"NEUROGENESIS_LLM_PROSE_MAX_MEMBERS must be positive (got {parsed}) — "
                      "using every member")
    # The prompt follows the model: a summarization model cannot be asked for v4's envelope.
    version = prose_version_for((getattr(gen, "identity", None) or {}).get("model"))
    return LlmSummarizer(generate=gen, gate=gate, entail_threshold=et, max_members=cap,
                         concurrency=_prose_concurrency(), on_failure=on_failure,
                         prompt_version=version)


def _prose_concurrency() -> int:
    """NEUROGENESIS_LLM_PROSE_CONCURRENCY: unset/blank means 1. A positive integer is used up to
    MAX_PROSE_CONCURRENCY. Anything else warns and means 1, the behaviour before the knob existed."""
    raw = (os.environ.get("NEUROGENESIS_LLM_PROSE_CONCURRENCY") or "").strip()
    if not raw:
        return 1
    try:
        parsed = int(raw)
    except ValueError:
        _warn(f"invalid NEUROGENESIS_LLM_PROSE_CONCURRENCY {raw!r} — one request at a time")
        return 1
    if parsed < 1:
        _warn(f"NEUROGENESIS_LLM_PROSE_CONCURRENCY must be positive (got {parsed}) — one request "
              "at a time")
        return 1
    if parsed > MAX_PROSE_CONCURRENCY:
        _warn(f"NEUROGENESIS_LLM_PROSE_CONCURRENCY {parsed} exceeds {MAX_PROSE_CONCURRENCY} — "
              f"using {MAX_PROSE_CONCURRENCY}")
        return MAX_PROSE_CONCURRENCY
    return parsed
