"""What every S2 transport shares: how the model is ASKED, and how its answer is PARSED.

`LlmSynthesizer` and `OllamaSynthesizer` differ only in URL, auth, structured-output flag, and
where the assistant text sits in the response envelope. Everything else -- the prompt/context
framing and the defensive parse of `{"claims": [...], "dropped_as_noise": [...]}` -- is one
contract, and it lives here so a second transport cannot quietly diverge from the first on it.

That matters most for `parse_claims`: by then the JSON is syntactically valid (`extract_json_object`
got that far) but its SCHEMA is untrusted output. Two copies of "be permissive
about class, strict about nothing else" is how one of them eventually starts trusting a field --
and that is not hypothetical. `source_seqs` bounding (`_bound_seqs`) and the missing-`claims`
raise were each written ONCE, on different branches, against the single-transport version of this
code: whichever had landed alone, the other transport would have shipped without it. Both live
here now, for both transports.
"""
from __future__ import annotations

import json
import math
import re
from typing import List, Optional, Sequence

from . import prompts, bounds
from .segment import ClaimUnit
from .synthesizer import SynthesisError, SynthesisResult, SynthesizedClaim


#: The shared claims envelope. Strict decoders require all properties and forbid extras.
#: A JSON object alone can still be a captured job's reply shape instead of claims.
CLAIMS_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "class": {"type": "string",
                          "enum": ["semantic", "procedural", "episodic", "prospective"]},
                "source_seqs": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["text", "class", "source_seqs"],
            "additionalProperties": False,
        }},
        "dropped_as_noise": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["claims", "dropped_as_noise"],
    "additionalProperties": False,
}


def _as_seq(value: object) -> Optional[int]:
    """One untrusted JSON value -> an event seq, or `None` if it isn't one.

    Accepts the numeric STRING form (`"12"`): a model asked for integers routinely answers with
    quoted ones, and an int-only filter turns that into an EMPTY `source_seqs`, which
    `validate.validate_nodes` then rejects as "no traceable source" -- strictly worse than the
    model omitting the field entirely, which correctly defaults to the whole unit. `bool` is
    excluded explicitly (`isinstance(True, int)` is True) and non-finite floats are dropped --
    same reasoning, and same exclusions, as `segment.is_finite_seq`."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value) if math.isfinite(value) else None
    if isinstance(value, str):
        try:
            parsed = float(value.strip())
        except ValueError:
            return None
        return int(parsed) if math.isfinite(parsed) else None
    return None


def _bound_seqs(raw: object, unit: ClaimUnit) -> List[int]:
    """Restrict citations to sequence numbers actually shown in the current claim unit."""
    allowed = list(unit.seqs)
    if not isinstance(raw, list):
        return allowed
    permitted = set(allowed)
    kept: List[int] = []
    for item in raw:
        seq = _as_seq(item)
        if seq is not None and seq in permitted and seq not in kept:
            kept.append(seq)
    return kept or allowed


def span_text(unit: ClaimUnit) -> str:
    """The text shown to the model and checked by the grounding gate."""
    if getattr(unit, "lossless", False):
        from .conversation import render_window_text
        return render_window_text(unit)
    return unit.joined_text()


def render_messages(unit: ClaimUnit, context: Sequence[str],
                    prompt_version: str = prompts.DEFAULT_PROMPT_VERSION) -> List[dict]:
    """The system/user pair for one claim-unit synthesis call. `context` is labeled and scoped
    explicitly as reference-resolution material, never claim content, so the model cannot
    mistake "here is what 'it' refers to" for "here is another thing to make a claim about"."""
    parts = []
    context = bounds.nearest_context(["", *context], 0)
    if context:
        parts.append(
            "=== CONTEXT (other spans from the same turn -- use ONLY to resolve references "
            "like pronouns or \"the file\"/\"that approach\"; do not produce claims about this "
            "content itself) ===\n" + "\n---\n".join(context))
    parts.append(
        f"=== SPAN TO CONVERT (event seqs {list(unit.seqs)} -- a claim's source_seqs must be "
        f"a subset of exactly these) ===\n{span_text(unit)}")
    version = prompts.unit_prompt_version(prompt_version, unit)
    if (trailer := prompts.trailer(version)) is not None:
        parts.append(trailer)
    return [
        {"role": "system", "content": prompts.get_prompt(version)},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def parse_claims(payload: dict, unit: ClaimUnit) -> SynthesisResult:
    """Parse the response and restrict citations to the current unit.

    An empty list is valid. A missing claims key raises SynthesisError. Entries
    lacking usable text are skipped without dropping other valid claims."""
    if "claims" not in payload:
        raise SynthesisError(
            "no_claims_key",
            "synthesizer response has no 'claims' key -- the model answered in a different "
            f"shape (top-level keys: {sorted(payload)!r}). Emit {{\"claims\": []}} for a span "
            "that warrants none; a bare single-claim object is not the contract (see prompts.v2).")

    claims: List[SynthesizedClaim] = []
    seen_claims = set()
    for raw in payload.get("claims") or []:
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("text") or "").strip()
        if not text:
            continue
        cls = str(raw.get("class") or "semantic")
        source_seqs = _bound_seqs(raw.get("source_seqs"), unit)
        # One model response can repeat a fact many times. These entries have the same
        # evidence; retain the first, without merging distinct wording/classes/citations.
        key = (text, cls, tuple(sorted(set(source_seqs))))
        if key in seen_claims:
            continue
        seen_claims.add(key)
        claims.append(SynthesizedClaim(text=text, cls=cls, source_seqs=source_seqs))
    # NOT bounded to the unit, unlike `source_seqs`: a stray seq here only over-reports what the
    # model declined to claim, and nothing downstream mints a node from it.
    dropped = [s for s in (_as_seq(v) for v in (payload.get("dropped_as_noise") or []))
               if s is not None]
    return SynthesisResult(claims=claims, dropped_as_noise=dropped)


#: A whole response wrapped in a markdown fence, with or without a language tag. Matched against
#: the STRIPPED content, so the fence must be the entire body -- a fence around one block of prose
#: that happens to contain JSON is left to `_outermost_object` below.
_FENCED = re.compile(r"\A```[A-Za-z0-9_+-]*[ \t]*\r?\n(?P<body>.*?)\r?\n?```\Z", re.DOTALL)


def _outermost_object(text: str) -> Optional[str]:
    """The first balanced `{...}` span in `text`, or None. String-aware: a brace inside a JSON
    string literal (`{"text": "use {} for a dict"}`) must not close the object, and a `\\"` must
    not end the string. Depth counting alone gets both wrong, and a claim's own text is exactly
    the place a stray brace or quote shows up."""
    start = text.find("{")
    if start == -1:
        return None
    depth, in_str, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None                                    # unbalanced: truncated output, nothing to parse


def extract_json_object(content: object) -> Optional[dict]:
    """Read one JSON object from a model response. Raise on malformed output."""
    if not isinstance(content, str):
        return None
    body = content.strip()
    if not body:
        return None
    fenced = _FENCED.match(body)
    if fenced:
        body = fenced.group("body").strip()
    for candidate in (body, _outermost_object(body)):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def claims_from_content(content: object, unit: ClaimUnit, *, source: str) -> SynthesisResult:
    """Decode and parse the model response using the shared claims contract."""
    if not isinstance(content, str) or not content.strip():
        raise SynthesisError("provider_incomplete",
                             f"{source} returned incomplete content: "
                             f"content_type={type(content).__name__} content={content!r}")
    payload = extract_json_object(content)
    if payload is None:
        raise SynthesisError("no_json_object",
                             f"{source} response contained no JSON object (a markdown fence or "
                             f"a preamble is tolerated, malformed JSON is not): {content!r}")
    return parse_claims(payload, unit)
