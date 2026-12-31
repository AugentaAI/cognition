"""Tests for cognition/ng_engine/novelty.py — the droplet/spark/founder novelty gate.

All embeddings are unit-norm (per contract.py), so cosine similarity = dot product.
Each test pins down one mathematical/behavioral claim of the gate.
"""
from __future__ import annotations

import numpy as np
import pytest

from cognition.ng_engine.novelty import NoveltyAssessment, assess, positive_neighbors, profile


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------
# FOUNDER
# ---------------------------------------------------------------------------

def test_founder_on_none_active_set():
    """Claim: an empty engram space (active_emb=None) yields decision='founder' with
    nu=1, no nearest neighbours, sim 0, and landing membrane -1."""
    x = _unit([1.0, 0.0, 0.0])
    a = assess(x, None, None, tau=0.35)
    assert a.decision == "founder"
    assert a.novelty == 1.0
    assert a.nearest_pos == []
    assert a.nearest_sim == 0.0
    assert a.landing_membrane == -1


def test_founder_on_empty_active_set():
    """Claim: a zero-length active array is treated exactly like None → founder."""
    x = _unit([0.0, 1.0, 0.0])
    a = assess(x, np.zeros((0, 3)), np.zeros(0, dtype=int), tau=0.5)
    assert a.decision == "founder"
    assert a.novelty == 1.0
    assert a.nearest_pos == []
    assert a.landing_membrane == -1


# ---------------------------------------------------------------------------
# DROPLET
# ---------------------------------------------------------------------------

def test_droplet_near_duplicate():
    """Claim: a near-duplicate (cos ~0.99) has nu ~0.01 < tau=0.35 → droplet;
    nearest ordering is best-first and the landing membrane is the nearest
    node's label."""
    base = _unit([1.0, 0.0, 0.0, 0.0])
    # Near-duplicate of `base`: cos ≈ 0.99.
    cand = _unit([0.99, np.sqrt(1 - 0.99 ** 2), 0.0, 0.0])
    active = np.stack([
        _unit([0.0, 0.0, 1.0, 0.0]),   # pos 0: orthogonal (sim 0)
        base,                           # pos 1: near-duplicate (sim ~0.99)
        _unit([0.5, 0.5, 0.5, 0.5]),    # pos 2: sim ~0.5*(0.99+0.141) ~0.57
    ])
    labels = np.array([7, 3, 9])
    a = assess(cand, active, labels, tau=0.35)
    assert a.decision == "droplet"
    # The gate compares in EMBEDDING_DTYPE (float32): exact to its rounding, ~1e-7.
    assert a.novelty == pytest.approx(1.0 - 0.99, abs=1e-7)
    # Best-first ordering: 1 (sim ~0.99), then 2 (~0.57), then 0 (0.0).
    assert a.nearest_pos == [1, 2, 0]
    assert a.nearest_sim == pytest.approx(0.99, abs=1e-7)
    assert a.landing_membrane == 3


def test_droplet_nu_just_below_tau():
    """Claim: strict droplet semantics — nu just below tau is still a droplet."""
    tau = 0.35
    target_sim = 1.0 - tau + 1e-6      # nu = tau - 1e-6 < tau
    cand = _unit([target_sim, np.sqrt(1 - target_sim ** 2)])
    active = np.array([[1.0, 0.0]])
    a = assess(cand, active, np.array([0]), tau=tau)
    assert a.decision == "droplet"
    assert a.novelty < tau


# ---------------------------------------------------------------------------
# SPARK
# ---------------------------------------------------------------------------

def test_spark_orthogonal_candidate():
    """Claim: a candidate orthogonal to every active node has max cosine 0,
    hence nu = 1 ≥ tau → spark."""
    active = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    cand = np.array([0.0, 0.0, 1.0])
    a = assess(cand, active, np.array([4, 5]), tau=0.35)
    assert a.decision == "spark"
    assert a.novelty == pytest.approx(1.0)
    assert a.nearest_sim == pytest.approx(0.0)
    # Still reports nearest neighbours + landing membrane even for a spark.
    assert set(a.nearest_pos) == {0, 1}
    assert a.landing_membrane in (4, 5)


def test_spark_anti_aligned_nu_above_one():
    """Claim: nu = 1 - cos can exceed 1 for anti-aligned candidates
    (nu in [0, 2]); still a spark."""
    active = np.array([[1.0, 0.0]])
    cand = np.array([-1.0, 0.0])
    a = assess(cand, active, np.array([0]), tau=0.35)
    assert a.decision == "spark"
    assert a.novelty == pytest.approx(2.0)
    assert a.nearest_sim == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# BOUNDARY + VALIDATION
# ---------------------------------------------------------------------------

def test_boundary_nu_exactly_tau_is_spark():
    """Claim: the gate uses >= semantics — nu exactly equal to tau is a SPARK
    (droplet requires strictly nu < tau)."""
    tau = 0.5
    # cos = 0.5 exactly → nu = 0.5 = tau.
    cand = np.array([1.0, 0.0])
    active = np.array([[0.5, np.sqrt(0.75)]])
    a = assess(cand, active, np.array([2]), tau=tau)
    assert a.novelty == pytest.approx(tau)
    assert a.decision == "spark"


@pytest.mark.parametrize("bad_tau", [-0.01, 1.01, 2.0, -5.0])
def test_tau_outside_unit_interval_raises(bad_tau):
    """Claim: tau outside [0, 1] is rejected with ValueError, even before any
    active-set inspection (also fires on an empty engram space)."""
    with pytest.raises(ValueError):
        assess(np.array([1.0, 0.0]), np.array([[1.0, 0.0]]), np.array([0]), tau=bad_tau)
    with pytest.raises(ValueError):
        assess(np.array([1.0, 0.0]), None, None, tau=bad_tau)


@pytest.mark.parametrize("ok_tau", [0.0, 1.0])
def test_tau_endpoints_are_valid(ok_tau):
    """Claim: tau in [0, 1] is inclusive — 0.0 and 1.0 are accepted."""
    a = assess(np.array([1.0, 0.0]), np.array([[1.0, 0.0]]), np.array([0]), tau=ok_tau)
    assert a.decision in ("droplet", "spark")


def test_tau_zero_everything_sparks():
    """Claim: with tau=0 even an exact duplicate (nu=0) sparks (nu >= tau)."""
    a = assess(np.array([1.0, 0.0]), np.array([[1.0, 0.0]]), np.array([0]), tau=0.0)
    assert a.novelty == pytest.approx(0.0)
    assert a.decision == "spark"


# ---------------------------------------------------------------------------
# k_nearest / nearest ordering
# ---------------------------------------------------------------------------

def test_k_nearest_truncates_and_orders():
    """Claim: nearest_pos has exactly min(k_nearest, n_active) entries in
    strictly best-first (descending similarity) order."""
    cand = np.array([1.0, 0.0])
    angles = [0.1, 0.4, 0.2, 0.9, 0.05]          # radians from candidate
    active = np.stack([[np.cos(t), np.sin(t)] for t in angles])
    a = assess(cand, active, np.arange(5), tau=0.99, k_nearest=3)
    assert a.nearest_pos == [4, 0, 2]            # smallest angles first
    sims = active @ cand
    assert a.nearest_sim == pytest.approx(float(sims[4]))
    # k larger than the active set: return them all, still ordered.
    a2 = assess(cand, active[:2], np.arange(2), tau=0.99, k_nearest=10)
    assert a2.nearest_pos == [0, 1]


def test_labels_none_landing_is_minus_one():
    """Claim: with labels=None the landing membrane is the sentinel -1."""
    a = assess(np.array([1.0, 0.0]), np.array([[1.0, 0.0]]), None, tau=0.35)
    assert a.landing_membrane == -1


# ---------------------------------------------------------------------------
# positive_neighbors
# ---------------------------------------------------------------------------

def test_positive_neighbors_filters_and_preserves_order():
    """Claim: positive_neighbors keeps only nearest neighbours with strictly
    positive cosine, preserving the nearest-first order of assessment.nearest_pos."""
    cand = np.array([1.0, 0.0, 0.0])
    active = np.stack([
        _unit([0.8, 0.6, 0.0]),      # pos 0: sim 0.8 (positive)
        np.array([0.0, 0.0, 1.0]),   # pos 1: sim 0.0 (not positive → dropped)
        _unit([-0.5, 0.0, 0.5]),     # pos 2: negative sim → dropped
        _unit([0.3, 0.0, 0.9]),      # pos 3: sim ~0.316 (positive)
    ])
    a = assess(cand, active, np.arange(4), tau=0.99, k_nearest=4)
    assert a.nearest_pos == [0, 3, 1, 2]
    assert positive_neighbors(a, cand, active) == [0, 3]


def test_positive_neighbors_empty_when_all_nonpositive():
    """Claim: a spark whose every near neighbour is orthogonal/anti-aligned has
    no bondable neighbours (it would found a new region bond-less)."""
    cand = np.array([0.0, 0.0, 1.0])
    active = np.stack([
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, -1.0]),
    ])
    a = assess(cand, active, np.arange(3), tau=0.35, k_nearest=3)
    assert a.decision == "spark"
    assert positive_neighbors(a, cand, active) == []


# ---------------------------------------------------------------------------
# DETERMINISM / TIES
# ---------------------------------------------------------------------------

def test_tie_break_is_stable_lowest_index_first():
    """Claim: with two exactly-equidistant actives, the stable argsort resolves
    the tie to the lower row index — the same choice on every call."""
    cand = np.array([1.0, 0.0])
    dup = np.array([np.cos(0.3), np.sin(0.3)])
    active = np.stack([dup, dup.copy()])       # identical sims → exact tie
    labels = np.array([11, 22])
    results = [assess(cand, active, labels, tau=0.35) for _ in range(5)]
    for a in results:
        assert a.nearest_pos == [0, 1]         # stable: index 0 wins the tie
        assert a.landing_membrane == 11
    # Full determinism across repeated calls.
    assert len({(r.decision, r.novelty, tuple(r.nearest_pos)) for r in results}) == 1


# ---------------------------------------------------------------------------
# profile() / describe()
# ---------------------------------------------------------------------------

def test_profile_droplet_fields_and_describe():
    """Claim: profile() carries the assessment into a NoveltyProfile with rounded
    nu/sim, real membrane label, and describe() renders a DROPLET narrative."""
    base = np.array([1.0, 0.0])
    cand = _unit([0.99, np.sqrt(1 - 0.99 ** 2)])
    a = assess(cand, np.stack([base]), np.array([3]), tau=0.35)
    p = profile(a, t_str="2026-07-08T00:00:00Z", node_id="n42", tau=0.35,
                nearest_ids=["n1"], heat_injected=0.125)
    assert p.decision == "droplet"
    assert p.node_id == "n42"
    assert p.threshold == 0.35
    assert p.novelty == round(a.novelty, 4)
    assert p.nearest_sim == round(a.nearest_sim, 4)
    assert p.landing_membrane == 3
    assert p.heat_injected == 0.125
    assert p.nearest_ids == ["n1"]
    d = p.describe()
    assert "DROPLET" in d
    assert "n42" in d and "n1" in d


def test_profile_spark_describe():
    """Claim: a spark assessment renders a SPARK narrative mentioning admission
    and bonding."""
    a = assess(np.array([0.0, 1.0]), np.array([[1.0, 0.0]]), np.array([0]), tau=0.35)
    p = profile(a, t_str="t1", node_id="nX", tau=0.35, nearest_ids=["nA"],
                heat_injected=1.0)
    assert p.decision == "spark"
    d = p.describe()
    assert "SPARK" in d
    assert "nX" in d and "nA" in d


def test_profile_founder_describe_and_none_membrane():
    """Claim: a founder profile maps landing_membrane -1 → None and describe()
    renders the FOUNDER narrative."""
    a = assess(np.array([1.0, 0.0]), None, None, tau=0.35)
    p = profile(a, t_str="t0", node_id="n0", tau=0.35, nearest_ids=[],
                heat_injected=0.0)
    assert p.decision == "founder"
    assert p.landing_membrane is None
    assert "FOUNDER" in p.describe()
    assert "n0" in p.describe()


# ------------------------------------------------------------------------ top-k selection
# `assess` selects the k nearest with `_top_k` (partition + tie resolution) instead of a full
# stable argsort. It must be EXACTLY equivalent: the selection decides which neighbours a spark
# bonds to, so a different pick on a tie is a different graph, not a different ordering.

def _ref(sims, k):
    return [int(i) for i in np.argsort(-np.asarray(sims), kind="stable")[:k]]


def test_top_k_matches_stable_argsort_on_a_boundary_tie():
    """The case `argpartition` alone gets wrong: the tie straddles the k-th position."""
    from cognition.ng_engine.novelty import _top_k
    sims = np.array([0.5, 0.5, 0.5, 0.5])
    assert _top_k(sims, 2) == [0, 1] == _ref(sims, 2)


def test_top_k_matches_stable_argsort_when_everything_ties():
    from cognition.ng_engine.novelty import _top_k
    sims = np.zeros(9)
    assert _top_k(sims, 3) == [0, 1, 2] == _ref(sims, 3)


def test_top_k_handles_k_at_and_above_n():
    from cognition.ng_engine.novelty import _top_k
    sims = np.array([0.1, 0.9, 0.5])
    assert _top_k(sims, 3) == _ref(sims, 3)
    assert _top_k(sims, 7) == _ref(sims, 3)          # clamped, not an error
    assert _top_k(np.array([0.4]), 1) == [0]


@pytest.mark.parametrize("decimals", [0, 1, 6])
def test_top_k_matches_stable_argsort_on_randomized_tie_heavy_input(decimals):
    """Coarse rounding manufactures ties at every position, including the k-th."""
    from cognition.ng_engine.novelty import _top_k
    rng = np.random.default_rng(11 + decimals)
    for _ in range(400):
        n = int(rng.integers(1, 60))
        k = int(rng.integers(1, 6))
        sims = np.round(rng.normal(size=n), decimals)
        assert _top_k(sims, k)[: min(k, n)] == _ref(sims, min(k, n))


def test_assess_nearest_pos_is_ordered_best_first():
    from cognition.ng_engine.novelty import assess
    A = np.eye(4)
    x = np.array([0.9, 0.4, 0.1, 0.0]); x /= np.linalg.norm(x)
    a = assess(x, A, None, tau=0.1, k_nearest=3)
    assert a.nearest_pos == [0, 1, 2]
    assert a.nearest_sim == pytest.approx(float(A[0] @ x))
