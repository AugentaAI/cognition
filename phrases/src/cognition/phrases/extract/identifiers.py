"""Domain identifiers: tracker keys, GitHub references, commit hashes, UUIDs, arXiv ids, versions,
branches, Workspaces and code symbols, plus product names written like a type (``name:``)."""
from __future__ import annotations

import re
from typing import List

from .. import normalize
from ..types import Phrase

#: Uppercase "KEY-123" shapes that are standards or encodings rather than tracker keys.
_NOT_TICKETS = frozenset({"UTF", "SHA", "ISO", "RFC", "HTTP", "TLS", "IPV", "MD", "X", "COVID",
                          "AES", "RSA", "ECDSA", "CVE"})

_TICKET = re.compile(r"\b([A-Z][A-Z0-9]{1,9})-(\d{1,6})\b")
#: "PR #12", "pull request 28", "issue #5", "PRs #3": an explicit kind, any number.
_GH_EXPLICIT = re.compile(r"\b(?:PRs?|[Pp]ull [Rr]equests?|[Ii]ssues?)\s*(#?)(\d{1,6})\b")
#: A bare "#28". Two digits at least: "#1" is usually a rank, not a reference.
_GH_BARE = re.compile(r"(?<![\w#&])#(\d{2,6})\b")
_UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_HEX = re.compile(r"(?<![\w.-])[0-9a-f]{7,40}(?![\w-])")
_ARXIV = re.compile(r"\barXiv[:\s]\s*(\d{4}\.\d{4,5})(?:v\d+)?\b", re.I)
_VERSION = re.compile(r"(?<![\w.])(v?\d+\.\d+\.\d+(?:\.\d+)?|v\d+\.\d+)(?![\w.]*\w)")
#: "branch 'demo/demo-13-fp32'" or "branch demo/demo-13": quoted, or containing a slash, so
#: "branch and" stays prose.
_BRANCH = re.compile(r"\bbranch(?:es)?\s+(?:[`'\"]([^`'\"\s]+)[`'\"]|([\w][\w.-]*/[\w./-]*[\w]))")
#: "passed on main", "rebased onto master": the default branch, named after a preposition and not
#: followed by a noun it modifies ("on main ideas").
_DEFAULT_BRANCH = re.compile(r"\b(?:on|onto|to|into|from|against|off|of)\s+(main|master)\b"
                             r"(?![\w-])(?!\s+(?!and\b|or\b|but\b|after\b|before\b|while\b|"
                             r"with\b|at\b|since\b|until\b)[a-z])")
_BACKTICK = re.compile(r"`([^`\n]{1,160})`")
_SCREAMING = re.compile(r"(?<![\w$])\$?[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b|(?<![\w$])\$[A-Z][A-Z0-9_]+\b")
_SNAKE = re.compile(r"(?<![\w.$])[a-z][a-z0-9]*(?:_[a-z0-9]+)+(?:\(\))?(?![\w])")
_CAMEL = re.compile(r"(?<![\w.$])[a-z][a-z0-9]*(?:[A-Z][a-z0-9]*)+(?:\(\))?(?![\w])")
#: Each repetition is one uppercase run then one lowercase/digit run, so a token splits exactly one
#: way. The earlier ``[A-Z][A-Za-z0-9]*?[a-z0-9]+`` accepted the same tokens but could split them
#: about 2^k ways, which a long mixed-case blob ending in ``_`` turned into exponential backtracking.
_PASCAL = re.compile(r"(?<![\w.$])[A-Z][a-z0-9]+(?:[A-Z]+[a-z0-9]+)+(?:\(\))?(?![\w])")
#: A dotted module path such as ``cognition.ng_fold.identity`` (no file extension, two dots or an
#: underscore, so ``e.g.`` and ``Node.js`` stay prose).
_MODULE = re.compile(r"(?<![\w./])[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*){2,}(?![\w./])")
#: An attribute access whose last part is camelCase (``book.itemId``).
_ATTRIBUTE = re.compile(r"(?<![\w./])[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*[A-Z][A-Za-z0-9_]*(?![\w(./])")
_CALL = re.compile(r"(?<![\w.])([A-Za-z_][A-Za-z0-9_]*)\(\)")
#: A bare major version after a word ("Renderer v4", "WPC v2"); dotted versions are `_VERSION`'s.
_MAJOR_VERSION = re.compile(r"(?<=[A-Za-z]\s)v(\d{1,3})(?![\w.])")
_ERRNO = re.compile(r"\bE(?:CONNRESET|CONNREFUSED|CONNABORTED|TIMEDOUT|NOENT|ACCES|PERM|PIPE|"
                    r"ADDRINUSE|NOTFOUND|HOSTUNREACH|NETUNREACH|EXIST|ISDIR|NOTDIR|MFILE|NOMEM|"
                    r"AGAIN|AI_AGAIN)\b")
#: A Workspace named next to the word: "the example-team workspace", "Workspace
#: demo-reading-club", or an id such as "ws-abcdef123456" anywhere.
_SLUG = r"[a-z0-9]+(?:-[a-z0-9]+)+"
_WORKSPACE = re.compile(rf"\b[Ww]orkspace\s+({_SLUG})\b|\b({_SLUG})\s+[Ww]orkspace\b|"
                        r"(?<![\w-])(ws-[0-9a-f]{8,})(?![\w-])")
_NOT_WORKSPACES = frozenset({"read-only", "write-only", "single-tenant", "multi-tenant",
                             "per-user", "per-project", "org-wide", "cross-org", "two-workspace"})

#: camelCase words that are names, not code.
_NOT_SYMBOLS = frozenset({"arxiv", "macos", "ios", "ipados", "iphone", "ipad", "ebay", "pnpm",
                          "devops", "github", "gitlab", "youtube"})
#: The last word of a PascalCase token that marks it as code rather than a product name.
_CODE_SUFFIXES = frozenset({
    "Workflow", "Kernel", "Request", "Response", "Result", "Error", "Exception", "Warning",
    "Config", "Client", "Server", "Store", "Service", "Handler", "Provider", "Manager", "Factory",
    "Builder", "Writer", "Reader", "Event", "Events", "Id", "Ids", "Type", "Types", "Schema",
    "Model", "Spec", "Port", "Adapter", "Protocol", "Test", "Tests", "Router", "Route", "Routes",
    "Hook", "Hooks", "Component", "Props", "State", "Context", "Options", "Settings", "Params",
    "Item", "Items", "List", "Map", "Set", "Queue", "Job", "Task", "Step", "Node", "Nodes",
    "Graph", "Table", "Index", "Snapshot", "Handback", "Use", "Record", "Records", "Entry",
    "Payload", "Envelope", "Batch", "Header", "Headers", "Policy", "Kind", "Status", "Out",
    "In", "Input", "Output", "Fn", "Func", "Callback", "Listener", "Stage", "Pass", "Annotation",
    "Phrase", "Candidate", "Decision", "Thresholds", "Search", "Cache", "Signal", "Buffer"})
_HUMP = re.compile(r"[A-Z]+[a-z0-9]*")


def _pascal_is_code(token: str, text: str, end: int) -> bool:
    """A PascalCase token is code when it carries a digit, ends in a code word, has three or more
    full words, or is called or dereferenced; otherwise it reads as a product or project name
    such as "DemoBook"."""
    bare = token.rstrip("()")
    if token.endswith("()") or any(c.isdigit() for c in bare):
        return True
    humps = _HUMP.findall(bare)
    if humps and humps[-1] in _CODE_SUFFIXES:
        return True
    if sum(len(h) >= 3 for h in humps) >= 3:
        return True
    following = text[end:end + 2]
    return following[:1] == "(" or (following[:1] == "." and following[1:2].isalpha())


def _phrase(text: str, start: int, end: int, value_norm: str, priority: int,
            confidence: float = 0.99) -> Phrase:
    return Phrase(type="identifier", value_norm=value_norm, source="rule", confidence=confidence,
                  start=start, end=end, value_raw=text[start:end], priority=priority)


def _hex_is_hash(token: str) -> bool:
    return any(c.isdigit() for c in token) and any(c.isalpha() for c in token)


def extract(text: str) -> List[Phrase]:
    found: List[Phrase] = []

    for m in _UUID.finditer(text):
        found.append(_phrase(text, m.start(), m.end(), normalize.uuid(m.group(0)), 0))

    for m in _BACKTICK.finditer(text):
        inner = m.group(1).strip()
        # A backticked path is a location (the location extractor sees the same span) and a
        # backticked command line is prose; only a single code token becomes a symbol here.
        if not inner or " " in inner or "/" in inner or re.search(r"\.[A-Za-z]{1,5}$", inner):
            continue
        found.append(_phrase(text, m.start(1), m.start(1) + len(m.group(1).rstrip()),
                             normalize.symbol(inner), 0))

    for m in _ARXIV.finditer(text):
        found.append(_phrase(text, m.start(), m.end(), normalize.arxiv(m.group(1)), 1))

    for m in _BRANCH.finditer(text):
        group = 1 if m.group(1) else 2
        found.append(_phrase(text, m.start(group), m.end(group), normalize.branch(m.group(group)), 1))

    for m in _DEFAULT_BRANCH.finditer(text):
        found.append(_phrase(text, m.start(1), m.end(1), normalize.branch(m.group(1)), 1, 0.8))

    for m in _TICKET.finditer(text):
        if m.group(1) in _NOT_TICKETS:
            continue
        found.append(_phrase(text, m.start(), m.end(), normalize.ticket(m.group(1), m.group(2)), 1))

    for m in _GH_EXPLICIT.finditer(text):
        # "PR 2" without '#' is usually a position in a stack of PRs, not a GitHub number.
        if not m.group(1) and int(m.group(2)) < 10:
            continue
        found.append(_phrase(text, m.start(), m.end(), normalize.github(m.group(2)), 1))

    for m in _GH_BARE.finditer(text):
        found.append(_phrase(text, m.start(), m.end(), normalize.github(m.group(1)), 1, 0.9))

    for m in _HEX.finditer(text):
        if _hex_is_hash(m.group(0)):
            found.append(_phrase(text, m.start(), m.end(), normalize.sha(m.group(0)), 1, 0.9))

    for m in _VERSION.finditer(text):
        found.append(_phrase(text, m.start(), m.end(), normalize.version(m.group(1)), 3, 0.9))

    for m in _MAJOR_VERSION.finditer(text):
        found.append(_phrase(text, m.start(), m.end(), normalize.version(m.group(1)), 3, 0.8))

    for m in _WORKSPACE.finditer(text):
        group = next(g for g in (1, 2, 3) if m.group(g))
        if m.group(group) in _NOT_WORKSPACES:
            continue
        found.append(_phrase(text, m.start(group), m.end(group),
                             normalize.workspace(m.group(group)), 1, 0.9))

    for m in _ERRNO.finditer(text):
        found.append(_phrase(text, m.start(), m.end(), normalize.symbol(m.group(0)), 4, 0.9))

    for pattern in (_SCREAMING, _SNAKE, _CAMEL, _PASCAL, _MODULE, _ATTRIBUTE):
        for m in pattern.finditer(text):
            token = m.group(0)
            if pattern is _CAMEL and (token.rstrip("()").lower() in _NOT_SYMBOLS
                                      or not re.search(r"[A-Z][a-z0-9]", token)):
                continue   # "arXiv" is a name; "kNN" is an abbreviation
            if pattern is _PASCAL:
                if len(token) < 5:
                    continue
                if not _pascal_is_code(token, text, m.end()):
                    found.append(_phrase(text, m.start(), m.end(), normalize.name(token), 4, 0.8))
                    continue
            found.append(_phrase(text, m.start(), m.end(), normalize.symbol(token.lstrip("$")), 4,
                                 0.9))

    for m in _CALL.finditer(text):
        found.append(_phrase(text, m.start(), m.end(), normalize.symbol(m.group(1)), 4, 0.9))

    return found
