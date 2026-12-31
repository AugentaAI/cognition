"""Chebyshev eigenvalue counting for the retention probe's lambda_m.

The opt-in retention probe needs one eigenvalue, lambda_m. The exact rung resolves m + 1
eigenpairs (~n*m^2, 358 s at 30k capped claims); `_kernel.eigcount` reads lambda_m off the
eigenvalue count instead and declines -- handing back to the exact rung -- where that inversion is
ill-posed. These tests pin the estimator against exact spectra, its guards against fixtures built
to fool it, the ladder in `HeatKernel.eigenvalue_at`, and that nothing stored moves when it runs.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine import heat as H
from cognition.ng_engine import replay, snapshot
from cognition.ng_engine._kernel import eigcount as C
from cognition.ng_engine._kernel.weights import build_weights
from cognition.ng_engine.heat import HeatKernel, _normalized_laplacian_sym_sparse as heat_laplacian
from cognition.ng_engine.pipeline import NGConfig
from cognition.ng_engine.synthetic import planted_nodes
from ng_engine_corpus import clustered_unit_vectors


@pytest.fixture(scope="module")
def knn():
    """A 2,400-node cosine kNN bond graph (k = 10) over clustered unit vectors, its heat-kernel
    Laplacian, and the exact spectrum."""
    x = clustered_unit_vectors(2400, dim=24, clusters=12, seed=5)
    W = build_weights(x, k=10, kernel="cosine")
    L = heat_laplacian(W)
    return W, L, np.linalg.eigvalsh(L.toarray())


def _keys(n, tag="node"):
    return [f"{tag}:{i}" for i in range(n)]


def _cliques(sizes):
    blocks = [sp.csr_matrix(np.ones((s, s)) - np.eye(s)) for s in sizes]
    return heat_laplacian(sp.block_diag(blocks, format="csr"))


# ---------------------------------------------------------------- probes and moments

def test_probe_signs_are_a_function_of_the_key_alone():
    keys = _keys(300)
    z = C.probe_signs(keys, 0, 600)
    assert z.shape == (300, 600) and set(np.unique(z)) == {-1.0, 1.0}
    assert np.array_equal(z, C.probe_signs(keys, 0, 600))                     # deterministic
    perm = np.random.default_rng(0).permutation(300)
    assert np.array_equal(C.probe_signs([keys[i] for i in perm], 0, 600), z[perm])   # by key
    assert np.array_equal(C.probe_signs(keys, 500, 530), z[:, 500:530])       # across a block
    assert np.array_equal(C.probe_signs(keys[:200], 0, 32), z[:200, :32])     # others leaving
    assert 0.4 < (z > 0).mean() < 0.6


@pytest.mark.parametrize("K", [16, 17])
def test_doubled_moments_equal_the_three_term_recurrence(K, knn):
    _, L, _ = knn
    z = C.probe_signs(_keys(L.shape[0]), 0, 8)
    got = C.chebyshev_moments(L, z, K)
    M = (L - sp.eye(L.shape[0])).tocsr()
    t0, t1 = z, M @ z
    want = [(z * t0).sum(0), (z * t1).sum(0)]
    for _ in range(2, K + 1):
        t0, t1 = t1, 2 * (M @ t1) - t0
        want.append((z * t1).sum(0))
    np.testing.assert_allclose(got, np.array(want), rtol=1e-11, atol=1e-8)


# ---------------------------------------------------------------- the estimate

def test_lambda_m_within_the_target_on_a_knn_graph(knn):
    _, L, exact = knn
    keys = _keys(L.shape[0])
    errs, covered = [], []
    for m in range(400, 500, 5):
        got = C.kpm_eigenvalue(L, m, keys)
        assert got.reason == "kpm" and got.value is not None
        err = abs(got.value - exact[m]) / exact[m]
        errs.append(err)
        covered.append(err <= 3.0 * got.rel_sd)
    errs = np.array(errs)
    assert np.mean(errs <= C.KPM_EPS) >= 0.9 and errs.max() <= 3 * C.KPM_EPS
    assert np.mean(covered) >= 0.9                                            # honest error bar


def test_the_second_stage_never_holds_more_than_one_block_of_probes(knn, monkeypatch):
    """The top-up builds its signs one KPM_BLOCK at a time, so memory stays at ~3 x n x KPM_BLOCK
    whatever the probe count -- 4,096 probes at once would be ~1 GB at 30k nodes. Blocking must
    not change the estimate: each probe's moments are computed independently."""
    _, L, _ = knn
    keys = _keys(L.shape[0])
    want = C.kpm_eigenvalue(L, 480, keys, eps=0.008)
    assert want.probes > C.KPM_PILOT                    # the second stage really ran
    widths = []
    real = C.probe_signs
    monkeypatch.setattr(C, "probe_signs",
                        lambda k, a, b: widths.append(b - a) or real(k, a, b))
    monkeypatch.setattr(C, "KPM_BLOCK", 16)
    got = C.kpm_eigenvalue(L, 480, keys, eps=0.008)
    assert max(widths) <= 32 and max(widths[1:]) <= 16  # the pilot, then blocks of 16
    assert got == want


def test_the_estimate_is_reproducible_to_the_bit(knn):
    _, L, _ = knn
    keys = _keys(L.shape[0])
    assert C.kpm_eigenvalue(L, 450, keys) == C.kpm_eigenvalue(L, 450, keys)


@pytest.mark.parametrize("sizes, index", [([60] * 40, 500), ([2100] + [1] * 100, 400),
                                          ([6] * 450, 450)],
                         ids=["40-cliques", "one-clique-plus-isolated", "450-small-cliques"])
def test_the_guards_decline_or_the_answer_is_right(sizes, index):
    """Degenerate clusters and gap edges, where the count jumps or is flat at the target: the
    estimator must hand back to the exact rung, or else still be within the target."""
    L = _cliques(sizes)
    exact = np.linalg.eigvalsh(L.toarray())[index]
    got = C.kpm_eigenvalue(L, index, _keys(L.shape[0]))
    assert got.value is None or abs(got.value - exact) <= C.KPM_EPS * exact, got
    assert got.value is None                       # and on these fixtures it does decline


def test_a_target_inside_the_bias_floor_is_declined(knn):
    _, L, _ = knn
    got = C.kpm_eigenvalue(L, 150, _keys(L.shape[0]))                        # 2/150 > 1%
    assert got.value is None and got.reason == "floor"


# ---------------------------------------------------------------- the ladder

def _spy_exact(monkeypatch):
    calls = []
    real = HeatKernel.eigenvalues
    monkeypatch.setattr(HeatKernel, "eigenvalues",
                        lambda self, count: calls.append(count) or real(self, count))
    return calls


def test_the_ladder_counts_where_it_can_and_solves_exactly_elsewhere(knn, monkeypatch):
    W, _, exact = knn
    keys = _keys(W.shape[0])
    calls = _spy_exact(monkeypatch)
    k = HeatKernel(W)
    lam = k.eigenvalue_at(450, probe_keys=keys)
    assert k.mixing_rung == "kpm" and not calls
    assert abs(lam - exact[450]) <= C.KPM_EPS * exact[450]
    k = HeatKernel(W)                                                         # no probe keys
    assert k.eigenvalue_at(450) == float(k.eigenvalues(451)[450]) and k.mixing_rung == "exact"
    k = HeatKernel(W)                                                         # below the gate
    k.eigenvalue_at(C.KPM_MIN_INDEX - 1, probe_keys=keys)
    assert k.mixing_rung == "exact"
    monkeypatch.setattr(H, "KPM_MIXING", False)
    k = HeatKernel(W)
    k.eigenvalue_at(450, probe_keys=keys)
    assert k.mixing_rung == "exact"


def test_a_declined_count_falls_back_to_the_exact_value(monkeypatch):
    W = sp.csr_matrix(np.ones((60, 60)) - np.eye(60))
    W = sp.block_diag([W] * 40, format="csr")
    k = HeatKernel(W)
    calls = _spy_exact(monkeypatch)
    got = k.eigenvalue_at(500, probe_keys=_keys(2400))
    assert k.mixing_rung in ("gap", "cluster", "budget") and calls
    assert got == float(k.eigenvalues(501)[500])


def test_the_ladder_keeps_small_spectra_exact():
    W = sp.csr_matrix(np.ones((200, 200)) - np.eye(200))
    k = HeatKernel(W)
    k.eigenvalue_at(100, probe_keys=_keys(200))
    assert k.mixing_rung == "exact"


# ---------------------------------------------------------------- in the fold

def test_counting_in_the_fold_moves_no_stored_state(monkeypatch):
    """Force the counting rung on a small capped fold (gate and floor lowered so m ~ 70 qualifies):
    it must actually answer, its retention values must stay close to the exact rung's, and every
    stored byte must be equal -- the probe only reaches the chronicle."""
    nodes = planted_nodes(n_membranes=10, per_membrane=60, dim=24, spread=0.3, seed=11,
                          arrival_gap_hours=6.0)[0]
    for x in nodes:
        x.metadata["token_count"] = 100
    cfg = replace(NGConfig(), membrane_token_cap=1000)
    t_now = max(x.timestamp for x in nodes) + timedelta(hours=1)
    monkeypatch.setattr(C, "KPM_MIN_INDEX", 1)
    monkeypatch.setattr(C, "BIAS_FLOOR", 0.0)
    monkeypatch.setattr(C, "KPM_COST_RATIO", 1e6)
    rungs = []
    real = HeatKernel.eigenvalue_at

    def spy(self, index, probe_keys=None):
        value = real(self, index, probe_keys)
        rungs.append(self.mixing_rung)
        return value

    monkeypatch.setattr(HeatKernel, "eigenvalue_at", spy)

    def fold(counting):
        monkeypatch.setattr(H, "KPM_MIXING", counting)
        state = replay(nodes, [], t_now, cfg, retention_probe=True)
        last = state.chronicle.by_stage("consolidation")[-1]
        return snapshot(state)["digest"], {p.membrane_index: p.retention for p in last.membranes}

    exact_digest, exact_ret = fold(False)
    rungs.clear()
    kpm_digest, kpm_ret = fold(True)
    assert "kpm" in rungs                                     # the counting rung really answered
    assert kpm_digest == exact_digest
    assert exact_ret.keys() == kpm_ret.keys()
    assert max(abs(kpm_ret[s] - exact_ret[s]) for s in exact_ret) <= 0.05
