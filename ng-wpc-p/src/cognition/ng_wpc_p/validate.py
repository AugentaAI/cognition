"""Check node structure, lexical grounding and self-contained wording.

Contract violations reject the claim. The caller chooses whether to reject
or record grounding failures. Wording issues produce warnings."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from . import grounding as _gates

CLASSES = ("semantic", "procedural", "episodic", "prospective")

_PRONOUN_START = re.compile(
    r"^(he|she|they|it|this|that|these|those|his|her|their|its|him|them|there|here)\b",
    re.IGNORECASE)
_DEIXIS = re.compile(
    r"\b(yesterday|today|tomorrow|last night|this morning|this afternoon|next week|"
    r"last week|this pr|that pr|the above|as mentioned|see above|said that|aforementioned|"
    r"the former|the latter|earlier today|just now)\b", re.IGNORECASE)
_TRUNCATED_END = re.compile(r"(\b(and|or|but|the|a|an|of|to|with|for|that|which|because|"
                           r"if|when|while)\s*|,|;|:|-|–|—|\.\.\.|…)$", re.IGNORECASE)
_CLASS_LEAK = re.compile(r"\b(semantic|procedural|episodic|prospective)\b", re.IGNORECASE)
#: A claim that IS a piece of the reply's own format: one of its keys, or a window's `[source` label, at the start of
#: the text. Only the start is checked, so a claim ABOUT the format ("the user asks for claims and dropped_as_noise
#: keys") stands.
_REPLY_FRAGMENT = re.compile(r"^\W*(?:claims|text|class|source_seqs|dropped_as_noise)\W*\s*:|^\s*\[source\b",
                             re.IGNORECASE)
MIN_WORDS, MAX_WORDS = 8, 120


@dataclass
class Rejection:
    node_id: Optional[str]
    reason: str


@dataclass
class LintWarning:
    node_id: str
    message: str


@dataclass
class ValidationReport:
    accepted: List[dict] = field(default_factory=list)
    rejected: List[Rejection] = field(default_factory=list)
    #: Every claim the grounding gate FAILED, recorded whether or not it was enforced. Under
    #: "enforce" this mirrors the ungrounded subset of `rejected`; under "record" it is the
    #: counterfactual -- what the shipped gate WOULD have discarded.
    ungrounded: List[Rejection] = field(default_factory=list)
    warnings: List[LintWarning] = field(default_factory=list)

    @property
    def accepted_ids(self) -> List[str]:
        return [n["node_id"] for n in self.accepted]


def _parse_ts(value) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def _contract_error(node: dict) -> Optional[str]:
    """The mechanically-certain checks. Returns a reason string, or `None`
    if the node satisfies the contract."""
    node_id = node.get("node_id")
    if not isinstance(node_id, str) or not node_id.strip():
        return "missing or empty node_id"

    text = node.get("text")
    if not isinstance(text, str) or not text.strip():
        return "missing or empty text"
    if _REPLY_FRAGMENT.search(text):
        # A broken answer's envelope taken for a claim, such as "dropped_as_noise: [23]}": 61 of one 1M-token
        # session's 21,592 claims, which the fold then grouped into engrams of their own.
        return "text is a fragment of the reply format"

    if _parse_ts(node.get("timestamp")) is None:
        return f"unparseable timestamp {node.get('timestamp')!r}"

    frame = node.get("frame")
    if not isinstance(frame, dict):
        return "missing frame"

    cls = frame.get("class")
    if cls not in CLASSES:
        return f"frame.class {cls!r} not in {CLASSES}"

    provenance = frame.get("provenance")
    if not isinstance(provenance, dict):
        return "missing frame.provenance"
    source_seqs = provenance.get("source_seqs")
    if not isinstance(source_seqs, list) or not source_seqs:
        # The anti-fabrication invariant: a claim with no source seq is a bug
        # by definition -- the synthesizer is never allowed to invent content.
        return "frame.provenance.source_seqs is empty -- claim has no traceable source"

    return None


def _lint(node: dict, *, seen_text: Dict[str, str]) -> List[str]:
    """WPC red flags on an otherwise-accepted claim. Advisory only."""
    hits: List[str] = []
    text = str(node.get("text") or "").strip()
    words = text.split()

    if words and _PRONOUN_START.match(text):
        hits.append(f"WPC-2 — opens with a pronoun/demonstrative ({words[0]!r})")
    if (m := _DEIXIS.search(text)):
        hits.append(f"WPC-2 — unresolved deixis {m.group(0)!r}")
    if len(words) < MIN_WORDS:
        hits.append(f"only {len(words)} words — likely a fragment, not a self-contained claim")
    elif len(words) > MAX_WORDS:
        hits.append(f"{len(words)} words — likely more than one claim (check WPC-1)")
    if _TRUNCATED_END.search(text):
        hits.append("WPC-3 — text ends mid-thought; the claim may be truncated")
    if (m := _CLASS_LEAK.search(text)):
        hits.append(f"class token {m.group(0)!r} appears inside text; class belongs in the "
                    f"schema only")
    prior_id = seen_text.get(text)
    if prior_id is not None:
        hits.append(f"duplicates node {prior_id!r} verbatim")
    else:
        seen_text[text] = node.get("node_id", "")
    return hits


def validate_nodes(nodes: List[dict], *, source_texts: Dict[str, str],
                   context_texts: Optional[Dict[str, List[str]]] = None,
                   actor_tokens: Optional[Dict[str, List[str]]] = None,
                   grounding: str = "enforce") -> ValidationReport:
    """Check structure, grounding and wording of the supplied nodes.

    Each source_texts entry is keyed by node ID. A missing source fails
    grounding. Include only context that the synthesizer could consult.
    Actor tokens may supply roles, source and tool names from the same
    experience. Direct callers default to strict grounding. The trajectory
    pipeline requests recording by default, preserving marked claims."""
    report = ValidationReport()
    context_texts = context_texts or {}
    actor_tokens = actor_tokens or {}
    enforce = grounding != "record"
    seen_text: Dict[str, str] = {}
    seen_ids: set = set()

    for node in nodes:
        node_id = node.get("node_id")

        reason = _contract_error(node)
        if reason is not None:
            report.rejected.append(Rejection(node_id=node_id, reason=reason))
            continue

        if node_id in seen_ids:
            report.rejected.append(Rejection(node_id=node_id,
                                             reason="duplicate node_id within this batch"))
            continue

        source = source_texts.get(node_id)
        if source is None:
            report.rejected.append(Rejection(node_id=node_id,
                                             reason="no source text registered for grounding"))
            continue

        context = [t for t in context_texts.get(node_id) or () if t]
        attested = [source, *context]
        entity_tokens = _gates.detect_speakers(attested) | set(actor_tokens.get(node_id) or ())
        pr_refs = _gates.detect_pr_refs(attested)
        if not _gates.is_grounded(node["text"], source=source, context=context,
                                  entity_tokens=entity_tokens, pr_refs=pr_refs):
            # The verdict is ALWAYS recorded; `grounding` only decides whether it is acted on.
            # Under "record" the claim survives but is STAMPED, so no downstream consumer can
            # mistake an unattested claim for an attested one -- the stamp is the whole point of
            # not simply switching the gate off. See `WpcConfig.grounding` for why this mode
            # exists at all.
            report.ungrounded.append(Rejection(node_id=node_id, reason="ungrounded"))
            if enforce:
                report.rejected.append(Rejection(node_id=node_id, reason="ungrounded"))
                continue
            node.setdefault("frame", {}).setdefault("provenance", {})["grounded"] = False

        seen_ids.add(node_id)
        for message in _lint(node, seen_text=seen_text):
            report.warnings.append(LintWarning(node_id=node_id, message=message))
        report.accepted.append(node)

    return report
