"""Locations: URLs and hosts, file paths, deployment environments, Kubernetes namespaces and
services. A file path also yields a case-folded ``file:<basename>`` alias over the same span, so a
question that names only the file still finds it."""
from __future__ import annotations

import re
from typing import List
from urllib.parse import urlsplit

from .. import normalize
from ..types import Phrase

_EXTENSIONS = ("ts|tsx|js|mjs|cjs|jsx|py|pyi|md|mdx|yaml|yml|json|jsonl|sh|bash|zsh|toml|tf|"
               "tfvars|hcl|sql|txt|csv|tsv|html|css|scss|go|rs|java|kt|rb|lock|ini|cfg|conf|env|"
               "tex|pdf|ipynb|tpl|proto|graphql|xml|svg|png|jpg|log|gz|zip|whl|dockerfile")
_URL = re.compile(r"https?://[^\s<>()\[\]{}\"'`]+", re.I)
#: A path with at least one slash. Trailing sentence punctuation is trimmed after matching. Not
#: after ``<`` or ``>``: "repos/<o>/<r>/actions/jobs" is a template, not the path "/actions/jobs".
_SLASHED = re.compile(r"(?<![\w/.:@<>-])(?:(?:~|\.{1,2})?/[\w@.+-]+(?:/[\w@.+-]*)*"
                      r"|[\w@.+-]+(?:/[\w@.+-]*)+)")
#: Well-known files that have no extension.
_PLAIN_FILE = re.compile(r"(?<![\w/.-])(README|CHANGELOG|LICENSE|CODEOWNERS|CONTRIBUTING|"
                         r"Dockerfile|Makefile|Justfile|Procfile|Gemfile|Rakefile|Jenkinsfile|"
                         r"Vagrantfile)(?![\w/.-])")
_BARE_FILE = re.compile(rf"(?<![\w/.-])[\w][\w.+-]*\.(?:{_EXTENSIONS})(?![\w/-])", re.I)
_HAS_EXTENSION = re.compile(rf"\.(?:{_EXTENSIONS})$", re.I)
_TOP_DIRS = frozenset({"apps", "packages", "src", "docs", "deploy", "tests", "test", "scripts",
                       "benchmarks", "lib", "bin", "cmd", "internal", "pkg", "config", "templates",
                       "charts", "migrations", "fixtures", "tmp", "var", "etc", "usr", "home",
                       ".github", ".claude", "node_modules"})
_HOST = re.compile(r"(?<![\w.@/-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+"
                   r"(?:com|ai|io|net|org|dev|app|sh|co|cloud|tech|xyz|me|us|uk|de|so)(?![\w.-])",
                   re.I)
_LOWER_SEGMENT = re.compile(r"^[a-z0-9._@+-]+$")
_IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?(?![\w.])")
_ENV = re.compile(r"\b(prod|production|staging|dev)\b", re.I)
#: "staging the report" is the verb, not the environment.
_STAGING_VERB = re.compile(r"\s+(?:the|a|an|this|that|these|those|its|their|our|my|it)\b")
_NAMESPACE = re.compile(r"\b([a-z0-9][a-z0-9-]*) namespace\b|\bnamespace ([a-z0-9][a-z0-9-]*)\b")
#: A hyphenated name ending in a service word, with an optional replica number
#: ("demo-task-server-2").
_SERVICE = re.compile(r"(?<![\w./-])[a-z][a-z0-9]*(?:-[a-z0-9]+)*-(?:api|server|service|worker|"
                      r"gateway|proxy|operator|controller|consumer|daemon|scheduler|engine|"
                      r"processor|runner)(?:-\d+)?(?![\w/-])")
#: A hyphenated name followed by the kind of workload it is ("book-sync pod", "book-sync Job").
_WORKLOAD = re.compile(r"(?<![\w./-])([a-z][a-z0-9]*(?:-[a-z0-9]+)+)\s+(?:pods?|[Jj]obs?|"
                       r"deployments?|containers?|sidecars?)\b")
#: Hyphenated adjectives that also sit before those words ("an ad-hoc deployment").
_NOT_WORKLOADS = frozenset({"ad-hoc", "one-off", "long-running", "short-lived", "read-only",
                            "multi-arch", "follow-up", "built-in", "self-hosted", "on-demand",
                            "in-cluster", "cross-org", "multi-tenant", "single-tenant",
                            "dev-only", "per-scope", "per-workspace", "per-tenant", "stand-in"})
_TRAILING = ".,;:!?)]}'\""
#: Product names spelled like a JavaScript file.
_NOT_FILES = frozenset({"node.js", "next.js", "nuxt.js", "vue.js", "react.js", "express.js",
                        "three.js", "d3.js", "deno.js", "bun.js"})


def _phrase(text: str, start: int, end: int, value_norm: str, priority: int,
            confidence: float = 0.95) -> Phrase:
    return Phrase(type="location", value_norm=value_norm, source="rule", confidence=confidence,
                  start=start, end=end, value_raw=text[start:end], priority=priority)


def _trim(text: str, start: int, end: int):
    while end > start and text[end - 1] in _TRAILING:
        end -= 1
    return start, end


def _looks_like_path(token: str) -> bool:
    """A slashed token is a path when it says so: an extension, a rooted or home-relative start,
    two or more slashes, or a well-known top directory. "and/or" and "Apples/Pears" are not."""
    if _HAS_EXTENSION.search(token) or token.startswith(("/", "~/", "./", "../")):
        return True
    parts = [p for p in token.split("/") if p]
    if parts and parts[0] in _TOP_DIRS:
        return True
    # Three bare segments are a path only in path case, and only when one of them is spelled like
    # a file-system name: "Red/Blue/Green" and "useless/redundant/expired" are lists.
    return (len(parts) >= 3 and all(_LOWER_SEGMENT.match(p) for p in parts)
            and any(re.search(r"[-_.\d]", p) for p in parts))


def _path_phrases(text: str, start: int, end: int, priority: int) -> List[Phrase]:
    token = text[start:end]
    out = [_phrase(text, start, end, normalize.path(token), priority)]
    basename = token.rstrip("/").rsplit("/", 1)[-1]
    if _HAS_EXTENSION.search(basename):
        out.append(_phrase(text, start, end, normalize.file(basename), priority))
    return out


def extract(text: str) -> List[Phrase]:
    found: List[Phrase] = []

    for m in _URL.finditer(text):
        start, end = _trim(text, m.start(), m.end())
        parts = urlsplit(text[start:end])
        if not parts.hostname:
            continue
        found.append(_phrase(text, start, end, normalize.url(parts.hostname, parts.path), 0))
        found.append(_phrase(text, start, end, normalize.host(parts.hostname), 0))

    for m in _SLASHED.finditer(text):
        start, end = _trim(text, m.start(), m.end())
        if end - start > 1 and _looks_like_path(text[start:end]):
            found.extend(_path_phrases(text, start, end, 3))

    for m in _BARE_FILE.finditer(text):
        start, end = _trim(text, m.start(), m.end())
        if text[start:end].lower() not in _NOT_FILES:
            found.extend(_path_phrases(text, start, end, 3))

    for m in _PLAIN_FILE.finditer(text):
        found.append(_phrase(text, m.start(), m.end(), normalize.path(m.group(1)), 3))
        found.append(_phrase(text, m.start(), m.end(), normalize.file(m.group(1)), 3))

    for m in _IPV4.finditer(text):
        address = m.group(0).split(":")[0]
        if all(int(octet) <= 255 for octet in address.split(".")):
            # Priority 2 so an address wins a tie with the version extractor ("127.0.0.1").
            found.append(_phrase(text, m.start(), m.end(), normalize.host(address), 2))

    for m in _HOST.finditer(text):
        if _HAS_EXTENSION.search(m.group(0)):
            continue
        found.append(_phrase(text, m.start(), m.end(), normalize.host(m.group(0)), 3, 0.9))

    for m in _ENV.finditer(text):
        if m.group(1).lower() == "staging" and _STAGING_VERB.match(text, m.end()):
            continue
        found.append(_phrase(text, m.start(), m.end(), normalize.environment(m.group(1)), 4, 0.8))

    for m in _NAMESPACE.finditer(text):
        group = 1 if m.group(1) else 2
        found.append(_phrase(text, m.start(group), m.end(group), normalize.namespace(m.group(group)),
                             4, 0.9))

    for m in _SERVICE.finditer(text):
        found.append(_phrase(text, m.start(), m.end(), normalize.service(m.group(0)), 4, 0.9))

    for m in _WORKLOAD.finditer(text):
        if m.group(1) in _NOT_WORKLOADS:
            continue
        found.append(_phrase(text, m.start(1), m.end(1), normalize.service(m.group(1)), 4, 0.85))

    return found
