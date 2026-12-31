"""Claim synthesis interface and deterministic offline implementation.

A synthesizer extracts claims from a single unit. Context can supply names
for ambiguous references, while citations stay within the source unit."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ContextManager, Dict, List, Optional, Protocol, Sequence, runtime_checkable

from cognition.at_classifier import argmax, class_posterior

from .segment import ClaimUnit

_UNIT_TO_FRAME_ROLE = {
    "user": "user", "assistant": "assistant", "tool": "tool",
    "outcome": "session", "session": "session",
}


@dataclass
class SynthesizedClaim:
    text: str
    cls: str
    source_seqs: List[int] = field(default_factory=list)


@dataclass
class SynthesisResult:
    claims: List[SynthesizedClaim] = field(default_factory=list)
    dropped_as_noise: List[int] = field(default_factory=list)
    #: Why a result with no claims has none, when the synthesizer can say. `"noise"`:
    #: the answer accounted for every shown seq in `dropped_as_noise`, the prompt's own shape
    #: for "nothing worth keeping". `"unexplained"`: it did not -- an empty list that drops
    #: less than the unit, or entries the parser could not read. `None` for a result with
    #: claims, or from a backend that does not say.
    empty: Optional[str] = None
    #: Request-local evidence for a custom renderer, captured from the actual
    #: messages submitted. Never infer it from the hidden raw source or retain
    #: it in a backend-wide cache. Built-in renderers use their exact source_text.
    attestation_text: Optional[str] = None


class SynthesisError(RuntimeError):
    """Classify an unusable answer by a stable error code and attempt count."""

    def __init__(self, code: str, message: str, *, attempts: int = 1):
        super().__init__(message)
        self.code = code if code in SYNTHESIS_CODES else "unclassified"
        self.attempts = attempts

    def __reduce__(self):
        return type(self), (self.code, str(self)), self.__dict__

    @property
    def retryable(self) -> bool:
        """Processing-worker retry: only an unusable answer actually resampled is final."""
        return self.attempts < 2 or self.code in {
            "malformed_response", "provider_incomplete", "unclassified",
        }


#: Every code a `SynthesisError` may carry. Each names an answer that ARRIVED and could not be
#: used; transport failures are `cognition.llm_transport.TransportError`, not these.
SYNTHESIS_CODES = frozenset({
    "no_claims_key",         # valid JSON in a different shape (no `claims` key)
    "no_json_object",        # no JSON object in the content at all
    "output_token_ceiling",  # finish_reason='length': cut off at max_tokens
    "provider_incomplete",   # empty content or finish_reason=error: provider incident
    "unclassified",          # an unknown code must not mask the original failure
    "malformed_response",    # the chat/completions envelope itself had no choice/content
})


@runtime_checkable
class Synthesizer(Protocol):
    def synthesize(self, unit: ClaimUnit, context: Sequence[str] = ()) -> SynthesisResult:
        ...


class SynthesisLimiter(Protocol):
    """The API's process-wide budget, shared by trajectory and document claims calls."""

    def model_call(self) -> ContextManager[None]: ...


def unit_frame(unit: ClaimUnit) -> Dict:
    """The classifier-facing structural frame for `unit` (public: `core.py` reuses it as the
    node's structural frame and for `trajectory_class`, so both are derived from the SAME
    structural view a synthesizer sees, not a re-guessed one).

    A DOCUMENT unit is not a trajectory and must not claim to be one: `class_posterior` routes
    on `modality`, and calling a paragraph "agent-trajectory" would type it by turn structure
    and telemetry (`_agent_trajectory_posterior`) instead of by its own surface cues
    (`_raw_posterior`). The modality rides on the paragraph events so the decoder's verdict --
    "doc" for prose, "config" for a settings file -- reaches the classifier unchanged.
    """
    if unit.kind == "document":
        modality = next((str(e.get("modality")) for e in unit.events if e.get("modality")), "doc")
        return {"modality": modality, "role": "document"}
    frame: Dict = {"modality": "agent-trajectory", "role": _UNIT_TO_FRAME_ROLE.get(unit.kind, "assistant")}
    tools = sorted({str(e.get("tool_name")) for e in unit.events if e.get("tool_name")})
    if tools:
        frame["tools"] = tools
    return frame


@dataclass
class IdentitySynthesizer:
    """Return the source text with a deterministic class label, without model calls."""

    backend = "identity"
    granularity = "unit"

    def synthesize(self, unit: ClaimUnit, context: Sequence[str] = ()) -> SynthesisResult:
        text = unit.joined_text()
        if not text:
            return SynthesisResult(dropped_as_noise=list(unit.seqs))

        cls = argmax(class_posterior(text, unit_frame(unit)))
        return SynthesisResult(claims=[SynthesizedClaim(text=text, cls=cls,
                                                        source_seqs=list(unit.seqs))])
