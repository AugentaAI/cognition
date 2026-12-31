"""Check that each content token in a claim has support in the source,
additional context, speaker names or issue references. This is a lexical
check and does not establish that the claim preserves the source's meaning."""
from __future__ import annotations

import re
from typing import Iterable, List, Optional, Set, Tuple

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_']*")
# Split camelCase and acronym-to-word boundaries before lowercasing. Digits stay attached
# (T15 is not T + 15). The engine/embedder tokenizers serve independent purposes.
_TOKEN_PARTS = re.compile(r"_+|(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SCAFFOLD = set(
    "the a an and or of to in on for with from that this it is are was were be been being as at "
    "by you your our their they we i he she them his her its ok okay yes no on off up down out "
    "then now here there so but if when while into over under about will would could should can "
    "may might not never pr issue no number "
    # Closed-class connectives and relativizers. None can carry a factual claim on its own, so
    # none can be the vehicle of a fabrication -- but a restatement cannot avoid them, and every
    # one that is missing here becomes a spurious "ungrounded" rejection of an otherwise faithful
    # claim. "which" in particular is PRESCRIBED BY THE PROMPT: this package's PROMPT_V2 asks
    # for the form "in <situation>, <actor> did <action>, which <outcome>", and this gate was then
    # rejecting the connective it had just demanded (8 of 11 rejections on an agent trajectory).
    "which who whom whose what whether because during after before via per also still just only "
    "both each than such".split())

_PR_REF = re.compile(r"#(\d+)")

_SPEAKER_PREFIX = re.compile(
    r"^([A-Z][A-Za-z.'-]+(?:\s[A-Z][A-Za-z.'-]+){0,3})\s*:\s*(.+)$", re.S)


def _speaker_of(text: str) -> Tuple[Optional[str], str]:
    """A leading 'Name: ...' prefix, or (None, text) if no confident marker is present."""
    m = _SPEAKER_PREFIX.match((text or "").strip())
    if m:
        return m.group(1), m.group(2).strip()
    return None, text or ""


def content_tokens(text: str) -> List[str]:
    """Attest both an identifier and its words, symmetrically in source and candidate.

    Whole tokens ignore underscores, so tool_name and toolName attest one another. Parts
    expose JSON keys such as headBranch to prose saying "branch" without admitting new words.
    Deduplicate within each raw token only; ordinary prose keeps its order and occurrences.
    """
    tokens: List[str] = []
    for raw in _TOKEN.findall(text or ""):
        whole = raw.lower().replace("_", "")
        parts = (part.lower() for part in _TOKEN_PARTS.split(raw))
        for token in dict.fromkeys([whole, *parts]):
            if len(token) > 1 and token not in _SCAFFOLD:
                tokens.append(token)
    return tokens


#: Inflectional/derivational endings stripped before comparing, LONGEST FIRST so "ations" wins
#: over "ions" over "s". Deliberately a fixed list and not a real stemmer: this module is
#: stdlib-only by design, and a wrong-but-consistent stem is harmless here (it only ever decides
#: whether two words are *variants of each other*, never what a word means).
_SUFFIXES = ("ization", "isation", "ations", "ements", "ations", "ation", "ement", "ingly",
             "ions", "ures", "ings", "edly", "ance", "ence", "ion", "ure", "ing", "ers",
             "est", "ies", "ed", "es", "er", "ly", "s")


def _stem(word: str) -> str:
    """`word` minus one recognized ending, when what remains is still a real stem (>=3 chars)."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _stem_eq(a: str, b: str) -> bool:
    """Allow common inflections of an attested token without accepting unrelated words."""
    if a == b:
        return True
    lo = min(len(a), len(b))
    if lo >= 3 and (a.startswith(b) or b.startswith(a)):
        return True
    sa, sb = _stem(a), _stem(b)
    return len(sa) >= 3 and len(sb) >= 3 and (sa == sb or sa.startswith(sb) or sb.startswith(sa))


def detect_speakers(texts: Iterable[str]) -> Set[str]:
    """Distinct 'Name' tokens from any 'Name: text' prefix across a batch of texts -- the
    per-batch entity-table half of the gate's evidence (a claim may legitimately name a
    speaker even in a unit that doesn't itself carry the prefix)."""
    names: Set[str] = set()
    for t in texts:
        speaker, _ = _speaker_of(t)
        if speaker:
            names |= set(content_tokens(speaker))
    return names


def detect_pr_refs(texts: Iterable[str]) -> Set[str]:
    """Distinct PR/issue numbers ('#42') across a batch -- lets a claim say 'PR #42'
    even when the source unit only ever wrote '42'."""
    refs: Set[str] = set()
    for t in texts:
        for m in _PR_REF.finditer(t or ""):
            refs.add(m.group(1))
    return refs


def _prefix_index(allowed: Iterable[str]) -> dict:
    """Bucket allowed tokens by their first 3 chars -- `_stem_eq`'s prefix relation can only
    hold between tokens sharing that prefix (both sides need `lo >= 3`), so a candidate token
    only ever needs to scan its own bucket instead of every allowed token."""
    index: dict = {}
    for a in allowed:
        if len(a) >= 3:
            index.setdefault(a[:3], []).append(a)
    return index


def is_grounded(candidate: str, *, source: str, context: Iterable[str] = (),
               entity_tokens: Iterable[str] = (), pr_refs: Iterable[str] = ()) -> bool:
    """True iff every content token of `candidate` is attested -- exactly OR as a morphological
    variant (`_stem_eq`) -- in `source`, `context`, or the entity table (names/PR numbers). An
    empty candidate never passes. Stemming widens WHICH FORM of an already-grounded word counts
    as attested; it never admits a token with no relative in the allowed set at all, so
    fabrication is still rejected exactly as before."""
    if not (candidate or "").strip():
        return False
    allowed = set(content_tokens(source))
    for c in context:
        allowed |= set(content_tokens(c))
    allowed |= {t.lower() for t in entity_tokens}
    prefix_index = _prefix_index(allowed)                # bucketed by first 3 chars, built once
    pr_set = set(pr_refs)
    for tok in content_tokens(candidate):
        if tok in allowed:
            continue
        if tok.isdigit() and tok in pr_set:
            continue
        if len(tok) >= 3 and any(_stem_eq(tok, a) for a in prefix_index.get(tok[:3], ())):
            continue
        return False
    return True
