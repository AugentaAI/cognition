"""Engram labels: each living engram's most distinctive terms, by class-based TF-IDF.

An engram's `summary` is one member's verbatim claim (the membrane core's), not its topic. The label
names the topic with no model call: every client-facing engram is one class whose document is its
members' claim text, and a term's weight in a class is BERTopic's default c-TF-IDF,

    W(t, c) = tf(t, c) / |c| * log(1 + A / f(t))

where tf(t, c) counts t in class c, |c| is the class's term count (the L1 normalisation), f(t) counts
t over every class, and A is the mean term count per class. A term is a unigram or a bigram of two
ADJACENT kept tokens; a stop word, a dropped token or punctuation breaks a phrase.

Three rules turn the weights into a label.

  * Exclude provenance tokens (`_ARTIFACT`). A cited file, path or commit hash is rare
    across classes, so it can outrank topical terms.
  * A LABEL TERM MUST BE SHARED. It must occur in at least `MIN_SUPPORT` of the engram's claims and
    in `MIN_SUPPORT_SHARE` of them, so one long claim cannot name the engram. When no term clears
    that share, the floor relaxes to `MIN_SUPPORT` and `label_support` says how little is shared.
  * A PHRASE BEATS ITS WORD. A picked bigram carrying at least `BIGRAM_PREFERENCE` of its word's
    weight replaces the word ("recall latency" over "latency").

`label_support` is the mean, over the label's terms, of the share of member claims that contain the
term: near 1 for an engram about one thing, low for a mixed one.

Labels are computed AFTER the digest, from the client-facing engrams (`application.run_job`), so a
label never enters the snapshot and cannot move a checkpoint. They are recomputed every pass: f(t)
and A move with the corpus, so an unchanged engram's label can drift. Deterministic: every tie
breaks on the term.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

#: Terms in a label.
LABEL_TERMS = 3
#: A label term occurs in at least this many of the engram's claims (fewer only when it has fewer).
MIN_SUPPORT = 2
#: ...and in at least this share of them, relaxed to `MIN_SUPPORT` when no term clears it.
MIN_SUPPORT_SHARE = 0.15
#: A picked word gives way to a bigram holding it whose weight is at least this share of its own.
BIGRAM_PREFERENCE = 0.5
#: Joins a label's terms.
SEPARATOR = " · "

_TOKEN = re.compile(r"[a-z][a-z0-9_+#./-]*[a-z0-9+#]|[a-z]")
#: A cited file, a path or URL, or a hex run of seven or more with a digit (a short commit SHA).
_ARTIFACT = re.compile(
    r".*\.(md|py|ts|tsx|js|jsx|mjs|cjs|json|jsonl|sh|yaml|yml|toml|sql|txt|log|csv|pdf|tex|html)$"
    r"|.*/.*|^(?=[a-f]*\d)[0-9a-f]{7,}$")
# Deliberately this module's own: each lexical consumer in the engine owns its stop list
# (`embedders._STOP`, `synthesize._STOP`), so tuning one cannot move another's output.
_STOP = frozenset("""
a about above after again against all almost along already also although am among an and another
any anyone anything are around as at back be became because been before being below between both
but by can cannot could did do does doing done down during e.g each either else etc even ever every
few for from further get gets got had has have having he her here hers herself him himself his how
however i i.e if in into is it its itself just less like made make makes many may me might more most
much must my myself near need needs neither no nor not now of off often on once one only onto or
other others otherwise our ours ourselves out over own per perhaps rather same see seen several
shall she should since so some still such than that the their theirs them themselves then there
therefore these they this those though through thus to too toward towards two under until up upon
us use used uses using very via was we well were what whatever when whenever where whereas whether
which while who whom whose why will with within without would yet you your yours yourself
yourselves
""".split())


def terms(text: str) -> List[str]:
    """`text` as label terms, in order with repeats: unigrams, then bigrams of adjacent kept tokens.
    A token is dropped when it is a stop word, a single character, all digits, or an artifact.
    Adjacent means separated by whitespace alone: a dropped token or any punctuation between two
    tokens ("latency: planted", "scan, then") breaks the phrase."""
    lowered = (text or "").lower()
    kept: List[str] = []
    end = 0
    for match in _TOKEN.finditer(lowered):
        if lowered[end:match.start()].strip():
            kept.append("")
        end = match.end()
        token = match.group().strip("./-")
        drop = (len(token) < 2 or token in _STOP or token.isdigit() or _ARTIFACT.match(token))
        kept.append("" if drop else token)
    words = [t for t in kept if t]
    return words + [f"{a} {b}" for a, b in zip(kept, kept[1:]) if a and b and a != b]


def class_tfidf(classes: Mapping[str, Sequence[str]]
                ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Counter]]:
    """c-TF-IDF over `{class: [document]}`: per class, each term's weight, and the number of the
    class's documents that contain it (its support). A class with no terms gets empty maps."""
    counts: Dict[str, Counter] = {}
    support: Dict[str, Counter] = {}
    for c, docs in classes.items():
        tf, df = Counter(), Counter()
        for doc in docs:
            found = terms(doc)
            tf.update(found)
            df.update(set(found))
        counts[c], support[c] = tf, df
    total = Counter()
    for tf in counts.values():
        total.update(tf)
    mean = sum(sum(tf.values()) for tf in counts.values()) / len(counts) if counts else 0.0
    weights: Dict[str, Dict[str, float]] = {}
    for c, tf in counts.items():
        size = sum(tf.values())
        weights[c] = {t: n / size * math.log(1.0 + mean / total[t]) for t, n in tf.items()}
    return weights, support


def pick_terms(weights: Mapping[str, float], support: Mapping[str, int], floor: int,
               k: int = LABEL_TERMS) -> List[str]:
    """The label's terms: the heaviest terms whose support reaches `floor`, at most `k`, sharing no
    word. Ties break toward the bigram, then on the term."""
    picked: List[str] = []
    for t, w in sorted(weights.items(), key=lambda kv: (-kv[1], -kv[0].count(" "), kv[0])):
        if support.get(t, 0) < floor:
            continue
        words = t.split()
        held = [p for p in picked if p in words]
        if held and len(words) > 1 and w >= BIGRAM_PREFERENCE * max(weights[p] for p in held):
            at = picked.index(held[0])
            picked = [p for p in picked if p not in held]
            picked.insert(at, t)
            continue
        if any(set(words) & set(p.split()) for p in picked):
            continue
        if len(picked) < k:
            picked.append(t)
    return picked


def engram_labels(engrams: Iterable, nodes: Mapping[str, object]) -> Dict[str, Tuple[str, float]]:
    """`{engram_id: (label, label_support)}` for `engrams` (each with `engram_id`, `member_ids`),
    every one of them a class. A member absent from `nodes` (cold, or gone) contributes nothing, as
    in `volume.member_token_volume`. An engram with no member text gets `("", 0.0)`."""
    classes: Dict[str, List[str]] = {}
    for e in engrams:
        classes[e.engram_id] = [getattr(nodes[m], "text", "") or "" for m in e.member_ids if m in nodes]
    weights, support = class_tfidf(classes)
    out: Dict[str, Tuple[str, float]] = {}
    for c, docs in classes.items():
        n = len(docs)
        if not n or not weights[c]:
            out[c] = ("", 0.0)
            continue
        relaxed = min(MIN_SUPPORT, n)
        floor = min(max(relaxed, math.ceil(MIN_SUPPORT_SHARE * n)), n)
        chosen = (pick_terms(weights[c], support[c], floor)
                  or pick_terms(weights[c], support[c], relaxed))
        share = sum(support[c][t] for t in chosen) / (n * len(chosen)) if chosen else 0.0
        out[c] = (SEPARATOR.join(chosen), round(share, 4))
    return out
