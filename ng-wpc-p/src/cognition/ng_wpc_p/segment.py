"""Group consecutive assistant messages or related tool events into claim units.

User messages, outcomes and nonempty session markers each form a single unit.
Boundaries depend on event structure and are determined before synthesis."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import List, Optional

_NOISE_TEXT = re.compile(
    r"system-reminder|<local-command|<command-name>|permission to use|"
    r"do you want to proceed|context (is )?(running )?low|"
    r"approaching.{0,20}context limit|tool_use_error",
    re.IGNORECASE,
)

SEGMENTATION_VERSION = "s2"
_NOISE_PREFIX = re.compile(r"\A(?:Base directory for this skill|\[Request interrupted by user)")

_MERGING_KINDS = frozenset({"assistant", "tool"})


def is_finite_seq(value: object) -> bool:
    """A sequence number is a finite real number excluding booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


@dataclass
class ClaimUnit:
    """One claim unit: a run of source CaptureEvents the synthesizer treats as one span."""

    kind: str                              # "user" | "assistant" | "tool" | "outcome" | "session"
    events: List[dict] = field(default_factory=list)   # source order, non-empty
    # Runtime telemetry only; never changes source rendering, identity or cache equality.
    extraction_formation: str = field(default="unit", kw_only=True, repr=False, compare=False)

    @property
    def seqs(self) -> List[int]:
        return [int(e["seq"]) for e in self.events if is_finite_seq(e.get("seq"))]

    @property
    def min_seq(self) -> int:
        seqs = self.seqs
        return min(seqs) if seqs else 0

    @property
    def max_seq(self) -> int:
        seqs = self.seqs
        return max(seqs) if seqs else 0

    @property
    def texts(self) -> List[str]:
        return [str(e.get("text") or "").strip() for e in self.events]

    def joined_text(self) -> str:
        """A deterministic plain-text rendering of the unit for a synthesizer/grounding
        check to read -- NOT a claim itself, just the source span in one string."""
        return "\n".join(t for t in self.texts if t)


def _is_noise(ev: dict) -> bool:
    """Deterministic denylist: system reminders, permission prompts, and harness
    boilerplate never reach the synthesizer. A structurally meaningful event (carries a
    `tool_name` even with empty text -- mirrors the ATC's own "don't scrub structure" stance)
    is kept; a text-and-structure-empty event, or one matching known harness chrome, is not."""
    kind = str(ev.get("kind") or "").lower()
    text = str(ev.get("text") or "").strip()
    tool_name = str(ev.get("tool_name") or "").strip()

    if kind == "session" and not text:
        return True                        # bare session marker -- no claim-worthy content
    if kind == "outcome" and not text:
        return True                        # ATC's own rule: a textless outcome maps to None
    # A structured denial is evidence of a refused action, even when its body
    # contains words that ordinarily identify a permission prompt.
    if ev.get("tool_status") == "denied" and kind in ("tool", "error"):
        return False
    if _NOISE_TEXT.search(text) or _NOISE_PREFIX.search(text):
        return True
    if kind == "msg" and ev.get("role") == "assistant" and len(text.split()) < 3:
        return True
    if not text and not tool_name:
        return True                        # nothing structural OR textual to synthesize from
    return False


def _unit_kind(ev: dict) -> str:
    kind = str(ev.get("kind") or "").lower()
    role = str(ev.get("role") or "").lower()
    if kind == "msg" and role == "user":
        return "user"
    if kind == "msg" and role == "assistant":
        return "assistant"
    if kind in ("tool", "error"):
        return "tool"
    if kind == "outcome":
        return "outcome"
    if kind == "session":
        return "session"
    # Unrecognized kind: fall back to role so it still lands somewhere sane rather than
    # vanishing silently; never merges (safer default -- see _MERGING_KINDS docstring).
    return "user" if role == "user" else "assistant" if role == "assistant" else "session"


def derive_terminal_state(events: List[dict]) -> str:
    """Only a clean final outcome marks the turn as resolved. Aborts remain neutral."""
    last = ""
    for ev in events or []:
        if not isinstance(ev, dict) or str(ev.get("kind") or "").lower() != "outcome":
            continue
        status = str(ev.get("tool_status") or "").strip().lower()
        text = str(ev.get("text") or "").lower()
        if status == "error" or "abort" in text or "fail" in text:
            last = "abort"
        elif status == "ok" or any(w in text for w in ("complete", "done", "resolved")):
            last = "complete"
    return "resolved" if last == "complete" else ""


def segment_events(events: List[dict]) -> List[ClaimUnit]:
    """`events[]` (seq-ordered CaptureEvent dicts) -> claim units. Pure, deterministic,
    order-preserving. Noise events (see `_is_noise`) never appear in any unit and are silently
    excluded -- dropping noise pre-LLM is a feature (junk nodes bond to each other and
    fabricate membranes), not a data-loss bug; nothing here fabricates or drops CONTENT."""
    kept = [e for e in events if isinstance(e, dict) and not _is_noise(e)]

    units: List[ClaimUnit] = []
    current: Optional[ClaimUnit] = None
    for ev in kept:
        k = _unit_kind(ev)
        if current is not None and current.kind == k and k in _MERGING_KINDS:
            current.events.append(ev)
            continue
        current = ClaimUnit(kind=k, events=[ev])
        units.append(current)
    return units
