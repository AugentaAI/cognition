"""NG — tiny helpers shared by engram.py, skills.py, and agents.py: the lineage-id numeric
suffix (for order-stable sorting), set-overlap Jaccard (for greedy best-overlap matching), and the
overlapping pairs that matching can ever accept."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def num_suffix(identifier: str) -> int:
    """Numeric index embedded in a lineage id ('e042' -> 42, 'sk003' -> 3), for order-stable
    sorting ('e1000' would otherwise sort before 'e999' as a string)."""
    digits = "".join(ch for ch in identifier if ch.isdigit())
    return int(digits) if digits else 0


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    """|a ∩ b| / |a ∪ b|; 0.0 when both are empty (no evidence of overlap, not undefined)."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def overlapping_pairs(left: Sequence[Sequence[str]],
                      right: Sequence[Sequence[str]]) -> List[Tuple[float, int, int]]:
    """`(jaccard(left[i], right[k]), i, k)` for every pair that shares at least one id, in the
    order the full double loop visits them: `i` ascending, then `k` ascending.

    A greedy matcher whose acceptance threshold is above 0 can never accept a pair with no shared
    id, since its Jaccard is 0. Scoring only the overlapping pairs therefore leaves every pair the
    matcher can reach -- and their relative order under any stable sort -- exactly as scoring all
    of them would, while visiting each pair through an inverted index instead of the full
    `len(left) * len(right)` product.

    The score is the same `jaccard` call, so every float is identical. Set iteration never decides
    an order here: candidate positions are sorted before they are scored."""
    owners: Dict[str, List[int]] = {}
    for k, ids in enumerate(right):
        for nid in set(ids):
            owners.setdefault(nid, []).append(k)
    pairs: List[Tuple[float, int, int]] = []
    for i, ids in enumerate(left):
        hits = sorted({k for nid in set(ids) for k in owners.get(nid, ())})
        pairs.extend((jaccard(ids, right[k]), i, k) for k in hits)
    return pairs
