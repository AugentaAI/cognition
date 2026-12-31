"""Literal retrieval over retained claims.

The analyzer recognizes typed phrases, model-labeled spans and consecutive
keywords. A keyword phrase matching fewer than RELAX_BELOW claims also
admits matching subphrases. The candidate set is the union of these results.
Each candidate records the constraints it satisfies.

Ranking weights constraints by log inverse frequency and aligns keywords
with the query embedding. A phrase and its subphrases contribute only their
highest weight. Broad phrases covering narrower ones can become facets.
Within a score tier, the ordering alternates between facets, then uses
the query dot product and the node ID to break ties.

A query time selects claims by their recording timestamp in the asker's
time zone. When the time window is the only constraint, interleave sessions
to cover the interval. Otherwise rank the claims inside that window.
"""
from __future__ import annotations

import math
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from . import hybrid
from .phrase_channels import CHANNELS
from .phrase_channels import Constraint as PhraseConstraint

STOPWORDS = frozenset("""
about above according after again against all also am an and any are as at be because been before
being below between both but by can could did do does doing done down during each either else etc
ever every few for from further get gets got had has have having he her here hers herself him
his how if in into is it its itself just let lets me more most my myself neither no nor not now of
off on once only or other our ours ourselves out over own per same she should so some such than
that the their theirs them themselves then there these they this those through to too under until
up upon us very via vs versus was we were what whats when where whether which while who whom whose
why will with within without would you your yours yourself yourselves himself
many much several anything something everything nothing anyone someone everyone anybody somebody
everybody nobody
describe describes explain explains find give know list mean meant means please show tell
""".split())

#: The words an ACTIVITY question is framed with ("what was done on October 13", "what did we work
#: on last week", "summarize Tuesday"). Framing only beside a time: there they ask for the window
#: itself, so they are dropped like `STOPWORDS` and the window is covered (TIME IS AN INDEX).
#: Without a time they are ordinary keywords ("the work queue").
ACTIVITY_WORDS = frozenset("""
accomplish accomplished achieve achieved activities activity change changed changes complete
completed going happen happened happening happens progress ship shipped summarise summarize
summarized summary update updates work worked working works
""".split())

#: Longest keyword phrase a run is cut into, and longest model span looked up. Longer runs are cut
#: into several phrases, each its own constraint.
MAX_PHRASE_TERMS = 6
MAX_SPAN_TERMS = 6
#: Query terms analyzed; the rest are ignored (a pasted paragraph is not a query).
MAX_QUERY_TERMS = 48
#: Attributed claims returned, best first; the union's size and each constraint's count are
#: reported beside them.
MAX_CANDIDATES = 200
PARENT_BREADTH = 10
PARENT_CONTAINMENT = 0.3
PARENT_COVERAGE = 0.9
RELAX_BELOW = 25
COVERAGE_BUCKETS = 48
MIN_BUCKET_SECONDS = 600

#: Query punctuation that ends a run: two words on either side of it are not one phrase.
_BREAKS = re.compile(r"[,;:?!()\[\]{}\"]|\.\s|\.$")
_TERM = re.compile(r"[a-z0-9]+")

#: ``time`` is a window on when claims were recorded (TIME IS AN INDEX); the rest are indices.
KINDS = ("rule", "span", "phrase", "term", "time")


@dataclass(frozen=True)
class QueryTerm:
    """One query term (`hybrid.tokenize`'s rule) and where it is: its code-point span in the query,
    its position among the terms, and its chunk (the punctuation-delimited stretch it is in)."""

    text: str
    start: int
    end: int
    position: int
    chunk: int


def query_terms(query: str) -> List[QueryTerm]:
    """The query's terms, in order, as `hybrid.tokenize` cuts them (lowercased ``[a-z0-9]`` runs,
    single letters dropped, single digits kept), with their spans and chunks."""
    text = (query or "").lower()
    out: List[QueryTerm] = []
    chunk, last_end = 0, 0
    for found in _TERM.finditer(text):
        word = found.group(0)
        if len(word) == 1 and not word.isdigit():
            continue
        if out and _BREAKS.search(text[last_end:found.start()]):
            chunk += 1
        out.append(QueryTerm(word, found.start(), found.end(), len(out), chunk))
        last_end = found.end()
        if len(out) >= MAX_QUERY_TERMS:
            break
    return out


@dataclass(frozen=True)
class LiteralConstraint:
    """One matched index; the claims satisfying it are the claims it attributes.

    ``kind`` is ``rule`` (a stored rule phrase, `rule` holds its predicate), ``time`` (claims
    recorded inside `rule`'s interval), ``span`` (a model phrase over exactly these terms),
    ``phrase`` (these terms, consecutively, in the claim) or ``term`` (this term in the claim).
    ``phrase`` holds the space-joined terms, or the rule phrase's value. ``within`` is the
    position of the keyword phrase this one is a sub-phrase of."""

    i: int
    kind: str
    phrase: str
    rule: Optional[PhraseConstraint] = None
    within: Optional[int] = None

    def document(self) -> dict:
        """Return one JSON object per constraint."""
        doc = {"i": self.i, "kind": self.kind, "phrase": self.phrase}
        if self.rule is not None:
            rule = self.rule.document()
            doc.update({k: rule[k] for k in ("channel", "value", "prefix", "t_from", "t_to",
                                              "num", "tol")})
        return doc

    def describe(self) -> dict:
        """The constraint as a reader sees it, without its query position."""
        out = {"kind": self.kind, "value": self.phrase}
        if self.rule is not None:
            out["channel"] = self.rule.channel
        return out


@dataclass(frozen=True)
class QueryAnalysis:
    """The query's constraints, and the query pieces that matched no index."""

    constraints: Tuple[LiteralConstraint, ...] = ()
    unmatched: Tuple[str, ...] = ()

    def describe(self) -> dict:
        return {"constraints": [c.describe() for c in self.constraints],
                "unmatched": list(self.unmatched)}


@dataclass(frozen=True)
class ConstraintCandidates:
    """The union of the claims each constraint attributes, in `rank_union`'s order, with their
    records (without embeddings).

    ``ranked`` is ``(node_id, q . x or None)`` in order; ``satisfies`` maps each returned claim to
    the positions (`LiteralConstraint.i`) of the constraints it satisfies; ``counts[i]`` is how many
    claims constraint ``i`` attributes in the scope and ``total`` the union's size, both before the
    `MAX_CANDIDATES` cut and after exclusions. ``weights[i]`` is ``idf[i] * alignment[i]``;
    ``facets`` are the constraints acting as facets, ``parents`` maps a constraint to the facets it
    falls under, and ``unscored`` are the facets and their sub-phrases.

    ``window`` is set when a time constraint held claims (TIME IS AN INDEX): ``from`` and ``to``
    (ISO instants, the hull of the query's intervals), ``claim_count``, ``session_count`` and
    ``document_count`` in it (`session_of`), and ``selection``, ``coverage`` or ``ranked``."""

    analysis: QueryAnalysis
    ranked: Tuple[Tuple[str, Optional[float]], ...] = ()
    records: Dict[str, dict] = field(default_factory=dict)
    total: int = 0
    satisfies: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    counts: Tuple[int, ...] = ()
    weights: Tuple[float, ...] = ()
    facets: Tuple[int, ...] = ()
    parents: Dict[int, Tuple[int, ...]] = field(default_factory=dict)
    idf: Tuple[float, ...] = ()
    alignment: Tuple[float, ...] = ()
    unscored: Tuple[int, ...] = ()
    window: Optional[dict] = None

    def ranked_ids(self) -> List[str]:
        return [n for n, _ in self.ranked if n in self.records]

    def attributed_to(self, i: int) -> List[str]:
        """The returned claims constraint ``i`` attributes, in rank order."""
        return [n for n in self.ranked_ids() if i in self.satisfies.get(n, ())]

    def weight_of(self, node_id: str) -> float:
        """A claim's score, its tier: each scored family of constraints once (`_score`)."""
        within = {c.i: c.within for c in self.analysis.constraints if c.within is not None}
        weights = {i: w for i, w in enumerate(self.weights)}
        return _score([i for i in self.satisfies.get(node_id, ()) if i in weights], weights,
                      self.unscored, within)

    def describe(self) -> dict:
        """Counts only: each constraint, how many claims it attributes, its idf, alignment and
        weight, whether it is a facet, which facets it falls under, which phrase it is a
        sub-phrase of, and the union's size."""
        value = {c.i: c.phrase for c in self.analysis.constraints}

        def at(values, i):
            return round(values[i], 3) if i < len(values) else 0.0

        out = []
        for c in self.analysis.constraints:
            row = {**c.describe(), "claims": self.counts[c.i] if c.i < len(self.counts) else 0,
                   "idf": at(self.idf, c.i), "alignment": at(self.alignment, c.i),
                   "weight": at(self.weights, c.i), "facet": c.i in self.facets}
            if c.i in self.parents:
                row["under"] = [value[p] for p in self.parents[c.i]]
            if c.within is not None:
                row["within"] = value[c.within]
            out.append(row)
        described = {"constraints": out, "unmatched": list(self.analysis.unmatched),
                     "candidates": int(self.total)}
        if self.window is not None:
            described["window"] = dict(self.window)
        return described

    def score_for(self, node_id: str) -> dict:
        """The retrieval evidence for one claim: how many constraints it satisfies, the weight of
        its tier, and its ``q . x``. A claim without an embedding has no dense component, and its
        value is 0."""
        rank, dense = next(((r, s) for r, (n, s) in enumerate(self.ranked, 1) if n == node_id),
                           (None, None))
        components = ([] if dense is None else
                      [{"method": "dense_inner_product", "value": float(dense), "rank": rank}])
        return {"method": "literal_constraints",
                "value": float(dense) if dense is not None else 0.0,
                "parameters": {"constraints": len(self.analysis.constraints),
                               "satisfied": len(self.satisfies.get(node_id, ())),
                               "weight": round(self.weight_of(node_id), 6),
                               "facets": len(self.facets),
                               "candidates": int(self.total)},
                "components": components}


# ------------------------------------------------------------------ the analysis

def _joined(terms: Sequence[QueryTerm]) -> str:
    return " ".join(t.text for t in terms)


def _runs(terms: Sequence[QueryTerm], keep) -> List[List[QueryTerm]]:
    """Maximal runs of terms that `keep` accepts, consecutive in position and in one chunk."""
    runs: List[List[QueryTerm]] = []
    for t in terms:
        if not keep(t):
            continue
        if runs and runs[-1][-1].position == t.position - 1 and runs[-1][-1].chunk == t.chunk:
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def _subruns(run: Sequence[QueryTerm], longest: int) -> Iterable[Tuple[int, int]]:
    for i in range(len(run)):
        for j in range(i + 1, min(len(run), i + longest) + 1):
            yield i, j


def _rule_phrases(query: str, asked_at, tz=None) -> List[Tuple[PhraseConstraint, Tuple[int, int]]]:
    """The rule pass over the query, as `phrase_channels` constraints with every occurrence's
    span. Consume all spans before deduplicating predicates, so repeated phrases cannot become
    keyword constraints. ``asked_at`` anchors relative time words, skipped without it; ``tz`` is
    whose calendar a day is (UTC when ``None``)."""
    from cognition.phrases import annotate_rule
    out: List[Tuple[PhraseConstraint, Tuple[int, int]]] = []
    for p in annotate_rule(query or "", asked_at, tz):
        if p.type not in CHANNELS or p.span is None:
            continue
        out.append((PhraseConstraint(len(out), p.type, p.value_norm, p.t_from, p.t_to,
                                     p.num_value), p.span))
    return out


def analyze(index, scope: str, query: str, asked_at=None, tz=None) -> QueryAnalysis:
    """The query's literal constraints against ``scope``'s indices (see the module docstring).

    ``index`` answers one question here, `probe`: which of the candidate rule phrases, times,
    keyword phrases and model spans exist in the scope. One call: the keyword candidates are every
    sub-run of the stopword-free runs BEFORE spans consume anything, and the runs that remain
    after are sub-runs of those, so no second probe is ever needed. A time in the query makes
    `ACTIVITY_WORDS` framing (TIME IS AN INDEX) whether or not claims were recorded in it: they
    frame a question about when, not a topic."""
    terms = query_terms(query)
    rules = _rule_phrases(query, asked_at, tz)
    framing = (STOPWORDS | ACTIVITY_WORDS if any(c.channel == "time" for c, _ in rules)
               else STOPWORDS)

    def in_rule(t: QueryTerm) -> bool:
        return any(t.start < end and start < t.end for _c, (start, end) in rules)

    free = [t for t in terms if not in_rule(t)]
    # Model spans may include stopwords ("need to", "no longer"); keyword runs may not.
    span_runs = _runs(free, lambda t: True)
    span_cands = {_joined(run[i:j]) for run in span_runs for i, j in _subruns(run, MAX_SPAN_TERMS)
                  if j - i > 1 or run[i].text not in framing}
    word_runs = _runs(free, lambda t: t.text not in framing)
    lex_cands = {_joined(run[i:j]) for run in word_runs for i, j in _subruns(run, MAX_PHRASE_TERMS)}
    rule_found, lex_found, span_found = index.probe(scope, [c for c, _ in rules],
                                                    sorted(lex_cands), sorted(span_cands))

    constraints: List[LiteralConstraint] = []
    unmatched: List[str] = []
    for c, _span in rules:
        if c.i in rule_found:
            constraints.append(LiteralConstraint(
                len(constraints), "time" if c.channel == "time" else "rule", c.value, c))
        else:
            unmatched.append(c.value)

    # Spans: longest first, then leftmost, never overlapping one already taken.
    taken: Set[int] = set()
    choices = sorted(((j - i, run[i].position, run[i:j]) for run in span_runs
                      for i, j in _subruns(run, MAX_SPAN_TERMS)
                      if _joined(run[i:j]) in span_found
                      and (j - i > 1 or run[i].text not in framing)),
                     key=lambda c: (-c[0], c[1]))
    for _length, _start, piece in choices:
        if any(t.position in taken for t in piece):
            continue
        taken.update(t.position for t in piece)
        constraints.append(LiteralConstraint(len(constraints), "span", _joined(piece)))

    # Keywords: what the spans left, cut greedily into the longest phrases the claims hold.
    rest = [t for t in free if t.position not in taken]
    for run in _runs(rest, lambda t: t.text not in framing):
        i = 0
        while i < len(run):
            for j in range(min(len(run), i + MAX_PHRASE_TERMS), i, -1):
                piece = _joined(run[i:j])
                if piece in lex_found:
                    constraints.append(LiteralConstraint(
                        len(constraints), "phrase" if j - i > 1 else "term", piece))
                    i = j
                    break
            else:
                unmatched.append(run[i].text)
                i += 1

    # One constraint per predicate: quantities share a label (e.g. qty:bytes) but require their
    # numeric values too. Equivalent quantities in different units are still one requirement.
    unique: List[LiteralConstraint] = []
    seen: Set[Tuple[object, ...]] = set()
    for c in constraints:
        rule = c.rule
        key = ((c.kind, c.phrase) if rule is None else
               (c.kind, rule.channel, rule.value, rule.t_from, rule.t_to, rule.num))
        if key not in seen:
            seen.add(key)
            unique.append(LiteralConstraint(len(unique), c.kind, c.phrase, c.rule))

    # Sub-phrases, longest first, each once, within the first phrase that holds it.
    for parent in list(unique):
        if parent.kind != "phrase":
            continue
        words = parent.phrase.split(" ")
        for length in range(len(words) - 1, 0, -1):
            for a in range(len(words) - length + 1):
                piece = " ".join(words[a:a + length])
                key = ("phrase" if length > 1 else "term", piece)
                if piece in lex_found and key not in seen:
                    seen.add(key)
                    unique.append(LiteralConstraint(len(unique), key[0], piece,
                                                    within=parent.i))
    return QueryAnalysis(tuple(unique), tuple(unmatched))


# ------------------------------------------------------------------ the order

def hierarchy(sets: Dict[int, Set[str]],
              eligible: Optional[Iterable[int]] = None) -> Dict[int, Tuple[int, ...]]:
    """``{constraint: the facets it falls under}`` by the facet rule (module docstring, ORDER 2).
    Only ``eligible`` constraints may be parents (all when ``None``)."""
    parents: Dict[int, Tuple[int, ...]] = {}
    can_parent = set(sets) if eligible is None else set(eligible)
    for a, ca in sets.items():
        if not ca:
            continue
        ps = tuple(sorted(b for b, cb in sets.items()
                          if b != a and b in can_parent and len(cb) >= PARENT_BREADTH * len(ca)
                          and len(ca & cb) >= PARENT_CONTAINMENT * len(ca)))
        if ps and len(ca & set().union(*(sets[b] for b in ps))) >= PARENT_COVERAGE * len(ca):
            parents[a] = ps
    return parents


def _dense_key(node_id: str, dense: Optional[float]):
    return (dense is None, -(dense or 0.0), node_id)


def _score(sat: Iterable[int], weights: Dict[int, float], unscored: Iterable[int],
           within: Dict[int, int]) -> float:
    """Sum constraint weights, counting each phrase and its subphrases once."""
    best: Dict[int, float] = {}
    skip = set(unscored)
    for i in sat:
        if i in skip:
            continue
        family = within.get(i, i)
        best[family] = max(best.get(family, 0.0), weights[i])
    return sum(best.values())


class UnionOrder(NamedTuple):
    """`rank_union`'s answer: the order, and what decided it, by constraint position."""

    order: List[str]
    weights: Dict[int, float]
    facets: Tuple[int, ...]
    parents: Dict[int, Tuple[int, ...]]
    idf: Dict[int, float]
    alignment: Dict[int, float]
    unscored: Tuple[int, ...]


def rank_union(profile: Sequence[Tuple[str, Tuple[int, ...], Optional[float]]],
               positions: Sequence[int], scope_size: int, *, scope_mean: Optional[float] = None,
               within: Optional[Dict[int, int]] = None,
               aligned: Optional[Iterable[int]] = None,
               facet_eligible: Optional[Iterable[int]] = None) -> UnionOrder:
    """The union's order (module docstring, ORDER).

    ``profile`` is ``(node_id, satisfied positions, q . x or None)`` for every claim in the union;
    ``positions`` the constraints' positions; ``scope_size`` N; ``scope_mean`` the scope's mean
    ``q . x`` (``None``: no alignment, every ``a_k`` is 1); ``within`` maps a sub-phrase's position
    to its phrase's; ``aligned`` are the positions alignment applies to, and ``facet_eligible`` the
    ones that may be facets (all when ``None``)."""
    within = within or {}
    sets: Dict[int, Set[str]] = {i: set() for i in positions}
    dense: Dict[str, Optional[float]] = {}
    for node_id, sat, d in profile:
        dense[node_id] = d
        for i in sat:
            sets.setdefault(i, set()).add(node_id)
    n = max(int(scope_size), len(profile), 1)
    idf = {i: (math.log(n / len(s)) if s else 0.0) for i, s in sets.items()}
    alignment = {i: 1.0 for i in sets}
    eligible = set(sets) if aligned is None else set(aligned) & set(sets)
    if scope_mean is not None and eligible:
        lift = {}
        for i in eligible:
            scored = [dense[x] for x in sets[i] if dense[x] is not None]
            lift[i] = max(0.0, (sum(scored) / len(scored)) - scope_mean) if scored else 0.0
        top = max(lift.values(), default=0.0)
        if top > 0:
            alignment.update({i: lift[i] / top for i in eligible})
    weights = {i: idf[i] * alignment[i] for i in sets}
    parents = hierarchy({i: s for i, s in sets.items() if i not in within}, facet_eligible)
    facets = tuple(sorted({p for ps in parents.values() for p in ps}))
    unscored = tuple(sorted(set(facets) | {i for i, phrase in within.items() if phrase in facets}))
    # Bucket once. Filtering the full profile for every distinct score is quadratic
    # when constraints give most claims their own tier, before the result cap applies.
    tiers: Dict[float, List[Tuple[str, Tuple[int, ...], Optional[float]]]] = {}
    for row in profile:
        level = round(_score(row[1], weights, unscored, within), 9)
        tiers.setdefault(level, []).append(row)
    order: List[str] = []
    for level in sorted(tiers, reverse=True):
        members = sorted(tiers[level], key=lambda row: _dense_key(row[0], row[2]))
        if not facets:
            order.extend(row[0] for row in members)
            continue
        groups: Dict[object, List[str]] = {}
        for node_id, sat, _dense in members:
            under = [f for f in facets if f in sat] or [None]
            for f in under:
                groups.setdefault(f, []).append(node_id)
        # Groups take turns in the order of their best claim; each group keeps `members`' order.
        first = {node_id: k for k, (node_id, _s, _d) in enumerate(members)}
        queues = sorted(groups.values(), key=lambda q: first[q[0]])
        taken: Set[str] = set()
        heads = [0] * len(queues)
        while len(taken) < len(members):
            for k, queue in enumerate(queues):
                while heads[k] < len(queue) and queue[heads[k]] in taken:
                    heads[k] += 1
                if heads[k] < len(queue):
                    taken.add(queue[heads[k]])
                    order.append(queue[heads[k]])
                    heads[k] += 1
    return UnionOrder(order, weights, facets, parents, idf, alignment, unscored)


def _relax(analysis: QueryAnalysis, profile):
    """Keep a sub-phrase only when the phrase it is within attributes fewer than `RELAX_BELOW`
    claims (analysis step 5); renumber what is kept, and drop claims nothing kept attributes. A
    window's claims all satisfy its time constraint, which is always kept, so none is dropped."""
    held: Dict[int, int] = {}
    for _node_id, sat, _d in profile:
        for i in sat:
            held[i] = held.get(i, 0) + 1
    kept = [c for c in analysis.constraints
            if c.within is None or held.get(c.within, 0) < RELAX_BELOW]
    if len(kept) == len(analysis.constraints):
        return analysis, profile
    new = {c.i: k for k, c in enumerate(kept)}
    constraints = tuple(LiteralConstraint(new[c.i], c.kind, c.phrase, c.rule,
                                          None if c.within is None else new[c.within])
                        for c in kept)
    rows = []
    for node_id, sat, d in profile:
        mapped = tuple(new[i] for i in sat if i in new)
        if mapped:
            rows.append((node_id, mapped, d))
    return QueryAnalysis(constraints, analysis.unmatched), rows


#: The coverage group every document's claims share (`session_of`): documents take one turn among
#: the sessions, so a batch of uploaded or memory files cannot crowd them out.
DOCUMENTS = "documents"


def session_of(node_id: str) -> Tuple[str, str, bool]:
    """``(session root, transcript, is a document)`` from a claim id's own coordinates.

    A turn's claim is ``{src}:{sid}:{seqs}#k`` (`ng_wpc_p`), and a subagent's transcript is its
    parent's ``sid`` plus ``/agent-…``, so its root is the parent's. A document's claim is
    ``{src}:{sid}:doc:{key}:…``: its transcript is the document and its root `DOCUMENTS`. An id of
    any other shape is a session of its own. Counts and turns only: no session id leaves this
    module."""
    parts = node_id.split(":", 2)
    if len(parts) < 3:
        return node_id, node_id, False
    src, sid, rest = parts
    if rest.startswith("doc:"):
        return DOCUMENTS, f"{src}:{sid}:{rest.split(':', 2)[1]}", True
    return f"{src}:{sid.split('/', 1)[0]}", f"{src}:{sid}", False


def _interleave(queues: Sequence[Sequence[str]]) -> List[str]:
    """Round-robin: the first of each queue in turn, then the second of each, skipping the empty."""
    out: List[str] = []
    depth = 0
    while True:
        taken = [q[depth] for q in queues if depth < len(q)]
        if not taken:
            return out
        out.extend(taken)
        depth += 1


def coverage_order(rows: Sequence[Tuple[str, Optional[float]]], start: float,
                   end: float) -> List[str]:
    """A window's claims in COVERAGE order (TIME IS AN INDEX): ``rows`` is ``(node_id, when it
    was recorded, in epoch seconds)`` and ``[start, end)`` the window, in epoch seconds too.

    A hierarchical round-robin, so any prefix is spread as evenly as the claims allow: session
    roots take turns, inside a root its transcripts (its own and each subagent's), inside a
    transcript the window's buckets (`COVERAGE_BUCKETS`, at least `MIN_BUCKET_SECONDS` wide),
    oldest first inside a bucket. Roots and transcripts go in the order they first appear, ties
    on their key. Equal turns rather than turns weighted by volume, because weighting by volume
    is what let one busy session crowd out the rest."""
    width = max(MIN_BUCKET_SECONDS, (end - start) / COVERAGE_BUCKETS)
    tree: Dict[str, Dict[str, Dict[int, List[Tuple[float, str]]]]] = {}
    first: Dict[str, float] = {}
    for node_id, at in rows:
        root, transcript, _doc = session_of(node_id)
        t = start if at is None else at
        bucket = int((t - start) // width)
        tree.setdefault(root, {}).setdefault(transcript, {}).setdefault(bucket, []).append(
            (t, node_id))
        first[root] = min(first.get(root, t), t)
        first[transcript] = min(first.get(transcript, t), t)

    def transcript_order(buckets: Dict[int, List[Tuple[float, str]]]) -> List[str]:
        return _interleave([[n for _t, n in sorted(buckets[b])] for b in sorted(buckets)])

    def root_order(transcripts) -> List[str]:
        keys = sorted(transcripts, key=lambda k: (first[k], k))
        return _interleave([transcript_order(transcripts[k]) for k in keys])

    roots = sorted(tree, key=lambda k: (first[k], k))
    return _interleave([root_order(tree[k]) for k in roots])


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


def _windowed(index, scope: str, analysis: QueryAnalysis, query_embedding, exclude_node_ids,
              limit: int) -> ConstraintCandidates:
    """`literal_candidates` when a time constraint holds claims (TIME IS AN INDEX): every claim
    in the window is a candidate, ranked by the other constraints read inside it, or in
    `coverage_order` when there are none."""
    rows, size, mean = index.window_profile(scope, analysis.constraints, query_embedding,
                                            exclude_node_ids=exclude_node_ids)
    if not rows:
        return ConstraintCandidates(analysis)
    recorded = {node_id: at for node_id, _sat, _d, at in rows}
    profile = [(node_id, sat, d) for node_id, sat, d, _at in rows]
    analysis, profile = _relax(analysis, profile)
    timed = {c.i for c in analysis.constraints if c.kind == "time"}
    positions = [c.i for c in analysis.constraints]
    topical = [c for c in analysis.constraints if c.kind != "time"]
    spans = [(c.rule.t_from, c.rule.t_to) for c in analysis.constraints if c.kind == "time"]
    start = min(f.timestamp() for f, _t in spans)
    end = max(t.timestamp() for _f, t in spans)
    weights: Dict[int, float] = {}
    idf: Dict[int, float] = {}
    alignment: Dict[int, float] = {}
    facets: Tuple[int, ...] = ()
    parents: Dict[int, Tuple[int, ...]] = {}
    unscored: Tuple[int, ...] = ()
    if topical:
        # The window is a filter, not a constraint to weigh: only the others order its claims.
        scored = [(node_id, tuple(i for i in sat if i not in timed), d)
                  for node_id, sat, d in profile]
        ranking = rank_union(scored, [c.i for c in topical], size, scope_mean=mean,
                             within={c.i: c.within for c in topical if c.within is not None},
                             aligned=[c.i for c in topical if c.kind in ("term", "phrase")],
                             facet_eligible=[c.i for c in topical
                                             if c.kind == "phrase" and c.within is None])
        order, selection = ranking.order, "ranked"
        weights, idf, alignment = ranking.weights, ranking.idf, ranking.alignment
        facets, parents, unscored = ranking.facets, ranking.parents, ranking.unscored
    else:
        order, selection = coverage_order([(n, recorded[n]) for n, _s, _d in profile],
                                          start, end), "coverage"
    served = order[:limit]
    records = index.records(scope, served) if served else {}
    dense = {node_id: d for node_id, _sat, d in profile}
    sat = {node_id: tuple(s) for node_id, s, _d in profile}
    counts = {i: 0 for i in positions}
    for _node_id, s, _d in profile:
        for i in s:
            counts[i] = counts.get(i, 0) + 1
    sessions = {session_of(n) for n, _s, _d in profile}
    window = {"from": _iso(start), "to": _iso(end), "claim_count": len(profile),
              "session_count": len({root for root, _t, doc in sessions if not doc}),
              "document_count": len({t for _r, t, doc in sessions if doc}),
              "selection": selection}
    return ConstraintCandidates(
        analysis, tuple((n, dense[n]) for n in served if n in records), records, len(profile),
        {n: sat[n] for n in served}, tuple(counts[i] for i in positions),
        tuple(weights.get(i, 0.0) for i in positions), facets, parents,
        tuple(idf.get(i, 0.0) for i in positions),
        tuple(alignment.get(i, 1.0) for i in positions), unscored, window)


def literal_candidates(index, scope: str, query: str, query_embedding, *, asked_at=None, tz=None,
                       exclude_node_ids: Optional[Iterable[str]] = None,
                       limit: int = MAX_CANDIDATES) -> ConstraintCandidates:
    """The claims in ``scope`` attributed by the literal constraints ``query`` matches: their
    union, with what attributes each, in `rank_union`'s order, or a time window's claims (see the
    module docstring). ``tz`` is the asker's zone, UTC when ``None``."""
    analysis = analyze(index, scope, query, asked_at, tz)
    if not analysis.constraints:
        return ConstraintCandidates(analysis)
    if any(c.kind == "time" for c in analysis.constraints):
        return _windowed(index, scope, analysis, query_embedding, exclude_node_ids, limit)
    profile, scope_size, scope_mean = index.profile(scope, analysis.constraints, query_embedding,
                                                    exclude_node_ids=exclude_node_ids)
    analysis, profile = _relax(analysis, profile)
    positions = [c.i for c in analysis.constraints]
    ranking = rank_union(profile, positions, scope_size, scope_mean=scope_mean,
                         within={c.i: c.within for c in analysis.constraints
                                 if c.within is not None},
                         aligned=[c.i for c in analysis.constraints
                                  if c.kind in ("term", "phrase")],
                         facet_eligible=[c.i for c in analysis.constraints
                                         if c.kind == "phrase" and c.within is None])
    served = ranking.order[:limit]
    records = index.records(scope, served) if served else {}
    dense = {node_id: d for node_id, _sat, d in profile}
    sat = {node_id: tuple(s) for node_id, s, _d in profile}
    counts = {i: 0 for i in positions}
    for _node_id, s, _d in profile:
        for i in s:
            counts[i] = counts.get(i, 0) + 1
    return ConstraintCandidates(
        analysis, tuple((n, dense[n]) for n in served if n in records), records, len(profile),
        {n: sat[n] for n in served}, tuple(counts[i] for i in positions),
        tuple(ranking.weights.get(i, 0.0) for i in positions), ranking.facets, ranking.parents,
        tuple(ranking.idf.get(i, 0.0) for i in positions),
        tuple(ranking.alignment.get(i, 1.0) for i in positions), ranking.unscored)


class LocalLiteralIndex:
    """Literal search over nodes and engram projections: O(scope) per query
    inside `prepared`, or per read without it. Prefer the store's phrase port (`read_phrases`, looked up through
    any caching decorator). Request-owned memory has no port: derive only deterministic rule
    phrases from its retained text and capture time, without writes or model annotations."""

    name = "local"

    def __init__(self, nodes, engrams, on_dimension_mismatch=None) -> None:
        self.nodes = nodes
        self.engrams = engrams
        self.on_dimension_mismatch = on_dimension_mismatch
        self._prepared = None

    @contextmanager
    def prepared(self, scope: str):
        """Share corpus preparation within ONE query, never between requests.

        Request-owned memory has no stored phrase index: annotating its full text again for
        the profile after the probe would duplicate the same work.
        The caller already holds the readers' publication snapshot where one is offered.
        Keep its records, terms and phrases together, and drop all of them even on refusal.
        """
        if self._prepared is not None:
            raise RuntimeError("local constraint corpus is already prepared")
        try:
            self._prepared = (scope, self._corpus(scope))
            yield
        finally:
            self._prepared = None

    def _corpus(self, scope: str):
        if self._prepared is not None and self._prepared[0] == scope:
            return self._prepared[1]
        records = {str(r["node_id"]): r for r in self.nodes.read_all(scope)}
        terms = {n: " ".join(hybrid.tokenize(r.get("text") or "")) for n, r in records.items()}
        reader = self.nodes
        while getattr(reader, "read_phrases", None) is None and getattr(reader, "inner", None):
            reader = reader.inner
        read_phrases = getattr(reader, "read_phrases", None)
        phrases: Dict[str, List[dict]] = {}
        if read_phrases is not None:
            for row in read_phrases(scope, sorted(records)):
                phrases.setdefault(str(row["node_id"]), []).append(row)
        else:
            from cognition.phrases import annotate_rule
            for node_id, record in records.items():
                phrases[node_id] = [
                    {"source": "rule", "type": p.type, "value_norm": p.value_norm,
                     "num_value": p.num_value, "t_from": p.t_from, "t_to": p.t_to}
                    for p in annotate_rule(record.get("text") or "", record.get("timestamp"))]
        return records, terms, phrases

    @staticmethod
    def _span(row: dict) -> Optional[str]:
        if row.get("source") != "model" or not row.get("value_raw"):
            return None
        return " ".join(hybrid.tokenize(row["value_raw"]))

    @staticmethod
    def _recorded(record: dict) -> Optional[datetime]:
        """When a claim was recorded: its timestamp parsed as an instant, as the writer derives
        `event_at` (naive is UTC), or ``None`` when it does not parse."""
        raw = str(record.get("timestamp") or "")
        try:
            at = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        return at if at.tzinfo else at.replace(tzinfo=timezone.utc)

    @staticmethod
    def _inside(at: Optional[datetime], rule: PhraseConstraint) -> bool:
        return at is not None and rule.t_from <= at < rule.t_to

    @classmethod
    def _holds(cls, terms: str, rows: List[dict], c: LiteralConstraint) -> bool:
        if c.kind == "term":
            return c.phrase in terms.split(" ")
        if c.kind == "phrase":
            return f" {c.phrase} " in f" {terms} "
        if c.kind == "span":
            return any(cls._span(r) == c.phrase for r in rows)
        return any(c.rule.matches(r) for r in rows)

    def probe(self, scope: str, rules: Sequence[PhraseConstraint], lexical: Sequence[str],
              spans: Sequence[str]) -> Tuple[Set[int], Set[str], Set[str]]:
        records, terms, phrases = self._corpus(scope)
        rows = [r for found in phrases.values() for r in found]
        stored_spans = {self._span(r) for r in rows} - {None}
        lex_found = {p for p in lexical if any(
            self._holds(t, [], LiteralConstraint(0, "phrase" if " " in p else "term", p))
            for t in terms.values())}
        recorded = [self._recorded(r) for r in records.values()]
        found = {c.i for c in rules
                 if (any(self._inside(at, c) for at in recorded) if c.channel == "time"
                     else any(c.matches(r) for r in rows))}
        return found, lex_found, {p for p in spans if p in stored_spans}

    def profile(self, scope: str, constraints: Sequence[LiteralConstraint], query_embedding, *,
                exclude_node_ids: Optional[Iterable[str]] = None
                ) -> Tuple[List[Tuple[str, Tuple[int, ...], Optional[float]]], int,
                           Optional[float]]:
        records, terms, phrases = self._corpus(scope)
        excluded = set(exclude_node_ids or ())
        q = np.asarray(query_embedding, dtype=np.float64)
        out: List[Tuple[str, Tuple[int, ...], Optional[float]]] = []
        for node_id in sorted(records):
            if node_id in excluded:
                continue
            sat = tuple(c.i for c in constraints
                        if self._holds(terms[node_id], phrases.get(node_id, []), c))
            if not sat:
                continue
            emb = records[node_id].get("embedding")
            score = None
            if emb:
                x = np.asarray(emb, dtype=np.float64)
                if x.shape != q.shape and self.on_dimension_mismatch is not None:
                    raise self.on_dimension_mismatch(int(q.shape[0]), int(x.shape[0]))
                score = float(x @ q)
            out.append((node_id, sat, score))
        return out, len(records), self._mean(records.values(), q)

    @staticmethod
    def _mean(records, q) -> Optional[float]:
        embedded = [np.asarray(r["embedding"], dtype=np.float64) for r in records
                    if r.get("embedding")]
        if embedded and all(x.shape == q.shape for x in embedded):
            return float(np.sum(embedded, axis=0) @ q) / len(embedded)
        return None

    def window_profile(self, scope: str, constraints: Sequence[LiteralConstraint],
                       query_embedding, *, exclude_node_ids: Optional[Iterable[str]] = None
                       ) -> Tuple[List[Tuple[str, Tuple[int, ...], Optional[float],
                                             Optional[float]]], int, Optional[float]]:
        """Rank claims inside the selected time window."""
        records, terms, phrases = self._corpus(scope)
        excluded = set(exclude_node_ids or ())
        q = np.asarray(query_embedding, dtype=np.float64)
        windows = [c for c in constraints if c.kind == "time"]
        others = [c for c in constraints if c.kind != "time"]
        inside: Dict[str, dict] = {}
        out: List[Tuple[str, Tuple[int, ...], Optional[float], Optional[float]]] = []
        for node_id in sorted(records):
            if node_id in excluded:
                continue
            at = self._recorded(records[node_id])
            sat = [c.i for c in windows if self._inside(at, c.rule)]
            if not sat:
                continue
            sat += [c.i for c in others
                    if self._holds(terms[node_id], phrases.get(node_id, []), c)]
            inside[node_id] = records[node_id]
            emb = records[node_id].get("embedding")
            score = None
            if emb:
                x = np.asarray(emb, dtype=np.float64)
                if x.shape != q.shape and self.on_dimension_mismatch is not None:
                    raise self.on_dimension_mismatch(int(q.shape[0]), int(x.shape[0]))
                score = float(x @ q)
            out.append((node_id, tuple(sorted(sat)), score, at.timestamp()))
        return out, len(inside), self._mean(inside.values(), q)

    def records(self, scope: str, node_ids: Sequence[str]) -> Dict[str, dict]:
        records = (self._prepared[1][0]
                   if self._prepared is not None and self._prepared[0] == scope
                   else {str(r["node_id"]): r for r in self.nodes.read_all(scope)})
        memberships = getattr(self.engrams, "living_members", None)
        living = (memberships(scope) if memberships is not None else {
            eid: self.engrams.member_node_ids(scope, eid)
            for eid in self.engrams.living_engram_ids(scope)})
        engram_of: Dict[str, str] = {}
        for eid in sorted(living):
            for nid in living[eid]:
                engram_of.setdefault(str(nid), eid)
        out: Dict[str, dict] = {}
        for node_id in node_ids:
            if node_id not in records:
                continue
            record = {k: v for k, v in records[node_id].items()
                      if k not in ("embedding", "engram_id")}
            if node_id in engram_of:
                record["engram_id"] = engram_of[node_id]
            out[node_id] = record
        return out
