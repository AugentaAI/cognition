"""Combine dense retrieval and Okapi BM25 with reciprocal rank fusion.

The caller selects the candidate pool. Hybrid mode searches members of
living engrams. Pool mode searches all retained claims. Both rank the
union of the two top-k lists and apply the budget in fused order."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

DENSE_K = 25
LEXICAL_K = 20
K1 = 1.2
B = 0.75
#: Reciprocal rank fusion's constant, the usual 60.
RRF_K = 60

_TERM = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """`text` as BM25 terms, in order, with repeats: lowercased `[a-z0-9]` runs, single letters
    dropped and single digits kept."""
    return [t for t in _TERM.findall((text or "").lower()) if len(t) > 1 or t.isdigit()]


class BM25:
    """Okapi BM25 over a fixed corpus of ``{node_id: text}``.
    ``idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))`` and a query term counted once per time it
    occurs in the query."""

    def __init__(self, docs: Mapping[str, str], k1: float = K1, b: float = B) -> None:
        self.k1, self.b = k1, b
        self.ids = list(docs)
        self.tf = [Counter(tokenize(docs[i])) for i in self.ids]
        self.len = [sum(tf.values()) for tf in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 0.0
        df: Counter = Counter()
        for tf in self.tf:
            df.update(tf.keys())
        n = len(self.ids)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def top(self, terms: Sequence[str], k: int, exclude: Iterable[str] = ()) -> List[Tuple[str, float]]:
        """The `k` best ``(node_id, score)``, best first, ties on node id; only nodes sharing a
        term with the query score at all."""
        known = [t for t in terms if t in self.idf]
        excluded = set(exclude)
        scored = []
        for doc, tf, length in zip(self.ids, self.tf, self.len):
            if doc in excluded:
                continue
            s = 0.0
            for t in known:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * length / (self.avg or 1)))
            if s > 0:
                scored.append((doc, s))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:k]


def fuse(dense: Sequence[str], lexical: Sequence[str], k: int = RRF_K) -> List[str]:
    """Reciprocal rank fusion of two ranked id lists: ``sum 1 / (k + rank)``, rank from 1, best
    first, ties on node id."""
    score: Dict[str, float] = {}
    for ranked in (dense, lexical):
        for rank, node_id in enumerate(ranked, start=1):
            score[node_id] = score.get(node_id, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda n: (-score[n], n))


@dataclass(frozen=True)
class HybridCandidates:
    """One question's candidates: each list's ``(node_id, score)`` best first, and every
    candidate's record (without its embedding)."""

    dense: List[Tuple[str, float]] = field(default_factory=list)
    lexical: List[Tuple[str, float]] = field(default_factory=list)
    records: Dict[str, dict] = field(default_factory=dict)

    def ranked_ids(self) -> List[str]:
        """The union, fused, keeping only ids that have a record."""
        return [n for n in fuse([n for n, _ in self.dense], [n for n, _ in self.lexical])
                if n in self.records]

    def score_for(self, node_id: str) -> dict:
        """Actual RRF value and only the measured channels containing this candidate."""
        components = []
        for method, pairs in (("dense_inner_product", self.dense), ("bm25", self.lexical)):
            for rank, (candidate, value) in enumerate(pairs, 1):
                if candidate == node_id:
                    components.append({"method": method, "value": float(value), "rank": rank})
                    break
        return {"method": "reciprocal_rank_fusion",
                "value": sum(1.0 / (RRF_K + component["rank"]) for component in components),
                "parameters": {"k": RRF_K}, "components": components}

    @property
    def overlap(self) -> int:
        return len({n for n, _ in self.dense} & {n for n, _ in self.lexical})


def ranked(pairs: Iterable[Tuple[str, float]]) -> List[Tuple[str, float]]:
    """Rank best first and break ties by node ID."""
    return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))


def in_process(records: Sequence[dict], query_embedding, terms: Sequence[str], *,
               dense_k: int = DENSE_K, lexical_k: int = LEXICAL_K,
               exclude_node_ids: Optional[Iterable[str]] = None,
               on_dimension_mismatch=None) -> HybridCandidates:
    """Rank the supplied records with dense retrieval and BM25.

    Excluded IDs are omitted from results but still contribute to the
    corpus statistics used by BM25.
    """
    excluded = set(exclude_node_ids or ())
    q = np.asarray(query_embedding, dtype=np.float64)
    embedded = [r for r in records if r.get("embedding") and r["node_id"] not in excluded]
    dense: List[Tuple[str, float]] = []
    if embedded:
        X = np.vstack([np.asarray(r["embedding"], dtype=np.float64) for r in embedded])
        if X.shape[1] != q.shape[0]:
            if on_dimension_mismatch is not None:
                raise on_dimension_mismatch(int(q.shape[0]), int(X.shape[1]))
            raise ValueError(f"query is {q.shape[0]}-d, corpus is {X.shape[1]}-d")
        dense = ranked((str(r["node_id"]), float(s)) for r, s in zip(embedded, X @ q))[:dense_k]
    lexical = BM25({str(r["node_id"]): r.get("text") or "" for r in records}).top(
        terms, lexical_k, exclude=excluded)
    wanted = {n for n, _ in dense} | {n for n, _ in lexical}
    by_id = {str(r["node_id"]): {k: v for k, v in r.items() if k != "embedding"}
             for r in records if str(r["node_id"]) in wanted}
    return HybridCandidates(dense=dense, lexical=lexical, records=by_id)
