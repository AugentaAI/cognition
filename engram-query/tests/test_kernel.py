"""Compare the blended similarity kernel with direct dot products."""
import math

import numpy as np
import pytest

from cognition.engram_query import (POLICY_ALPHA, AlphaBlendedSimilarityKernel, best_match,
                                    engram_centroids, policy_kernel)


def test_alpha_must_lie_in_open_unit_interval():
    AlphaBlendedSimilarityKernel(alpha=0.5)          # fine, interior point
    for bad in (0.0, 1.0, -0.1, 1.1):
        with pytest.raises(ValueError):
            AlphaBlendedSimilarityKernel(alpha=bad)


def test_score_matches_the_closed_form():
    kernel = AlphaBlendedSimilarityKernel(alpha=0.5)
    q = np.array([1.0, 0.0])
    x = np.array([1.0, 0.0])          # q^T x = 1
    c = np.array([0.0, 1.0])          # q^T c = 0
    assert kernel.score(q, x, c) == pytest.approx(0.5 * 1.0 + 0.5 * 0.0)


def test_engram_centroids_is_the_normalized_member_sum():
    nodes = [
        {"node_id": "n1", "engram_id": "A", "embedding": [1.0, 0.0]},
        {"node_id": "n2", "engram_id": "A", "embedding": [0.0, 1.0]},
        {"node_id": "n3", "engram_id": "B", "embedding": [1.0, 0.0]},
    ]
    centroids = engram_centroids(nodes)
    expected_a = np.array([1.0, 1.0]) / math.sqrt(2)
    assert centroids["A"] == pytest.approx(expected_a)
    assert centroids["B"] == pytest.approx(np.array([1.0, 0.0]))


def test_centroid_breaks_a_direct_cosine_tie():
    """n1 (alone in engram A) and n3 (in engram C with n4) both match q with q^T x = 1 —
    an identical direct-cosine score. The blend must still prefer n1: A's centroid IS n1
    (a singleton engram's centroid equals its one member), so n1's engram-level term is
    also 1; C's centroid is dragged toward n4, so its engram-level term is only 1/sqrt(2).
    """
    q = np.array([1.0, 0.0])
    candidates = [
        {"node_id": "n1", "engram_id": "A", "embedding": [1.0, 0.0]},
        {"node_id": "n3", "engram_id": "C", "embedding": [1.0, 0.0]},
        {"node_id": "n4", "engram_id": "C", "embedding": [0.0, 1.0]},
    ]
    kernel = AlphaBlendedSimilarityKernel(alpha=0.5)
    node, score = best_match(q, candidates, kernel)
    assert node["node_id"] == "n1"
    assert score == pytest.approx(1.0)
    # n3's score is strictly lower: 0.5*1 + 0.5*(1/sqrt(2)) < 1
    n3_score = kernel.score(q, np.array([1.0, 0.0]), engram_centroids(candidates)["C"])
    assert n3_score == pytest.approx(0.5 + 0.5 / math.sqrt(2))
    assert n3_score < score


def test_alpha_near_one_recovers_pure_node_cosine():
    """As alpha -> 1, f(x_i) -> q^T x_i: the engram-level term vanishes, so a direct-cosine
    tie stays a tie (both candidates score ~equally, first-seen wins deterministically)."""
    q = np.array([1.0, 0.0])
    candidates = [
        {"node_id": "n1", "engram_id": "A", "embedding": [1.0, 0.0]},
        {"node_id": "n3", "engram_id": "C", "embedding": [1.0, 0.0]},
        {"node_id": "n4", "engram_id": "C", "embedding": [0.0, 1.0]},
    ]
    kernel = AlphaBlendedSimilarityKernel(alpha=0.999999)
    node, score = best_match(q, candidates, kernel)
    assert node["node_id"] == "n1"        # first-seen tiebreak
    assert score == pytest.approx(1.0, abs=1e-4)


def test_best_match_returns_none_when_no_candidate_has_an_embedding():
    node, score = best_match(np.array([1.0, 0.0]), [], AlphaBlendedSimilarityKernel(alpha=0.5))
    assert node is None
    assert score == float("-inf")


def test_policy_alpha_is_the_neutral_midpoint():
    assert POLICY_ALPHA == 0.5


def test_policy_kernel_applies_the_policy_and_nothing_else():
    k = policy_kernel()
    assert isinstance(k, AlphaBlendedSimilarityKernel)
    assert k.alpha == POLICY_ALPHA


def test_policy_kernel_returns_a_fresh_instance_each_call():
    """`AlphaBlendedSimilarityKernel` is a mutable dataclass, so handing out a shared singleton
    would let one caller's `k.alpha = ...` silently re-point every other caller's kernel."""
    assert policy_kernel() is not policy_kernel()


def test_the_kernel_still_refuses_to_guess_an_alpha():
    with pytest.raises(TypeError):
        AlphaBlendedSimilarityKernel()


def test_the_policy_value_is_a_legal_alpha():
    """Guards the pin against the guard: POLICY_ALPHA must satisfy the (0, 1) constraint, or
    `policy_kernel()` raises and the pin is unusable."""
    assert 0.0 < POLICY_ALPHA < 1.0
