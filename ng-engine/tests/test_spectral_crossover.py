"""Evidence for `spectral.DENSE_CROSSOVER`: above it the Lanczos spectrum flip must be
as good as dense `eigh` for everything the fold reads.

Compare the principal angles and resulting partitions on the cosine k-NN graph
of clustered, anisotropic float32 unit vectors near the solver crossover.
"""
import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from cognition.ng_engine import membrane
from cognition.ng_engine._kernel import laplacian as L
from cognition.ng_engine._kernel import spectral as S
from cognition.ng_engine._kernel import weights
from ng_engine_corpus import clustered_unit_vectors

M = 11                       # kmax + 1: what form_membranes asks for
DENSE = 10 ** 9              # a crossover no test graph reaches: forces dense eigh


def _fold_laplacian(n, seed=0, noise=0.8):
    x = clustered_unit_vectors(n, seed=seed, noise=noise)
    w = weights.build_weights(x, k=5, kernel="cosine")
    return w, L.normalized_sym(w)[0]


def _n_components(w):
    return connected_components(w, directed=False)[0]


def _eigsh_spy(monkeypatch):
    calls = []
    real = S.spla.eigsh

    def spy(a, **kw):
        calls.append(kw)
        return real(a, **kw)

    monkeypatch.setattr(S.spla, "eigsh", spy)
    return calls


def test_default_crossover_is_the_documented_value():
    assert S.DENSE_CROSSOVER == 256
    assert S.smallest_eigpairs.__defaults__[0] == S.DENSE_CROSSOVER


@pytest.mark.parametrize("n", [257, 600, 1200, 2048])
def test_flip_matches_dense_on_fold_laplacians(monkeypatch, n):
    """Above the crossover the default path is the flip, and it is exact where PCCA+ looks:
    eigenvalues, residuals, and the largest principal angle of the bottom-m subspace."""
    w, lsym = _fold_laplacian(n, seed=n)
    assert _n_components(w) == 1, "fixture must be connected, or this silently tests dense"
    calls = _eigsh_spy(monkeypatch)
    w_flip, v_flip = S.smallest_eigpairs(lsym, M)                      # shipped default
    assert len(calls) == 1 and "sigma" not in calls[0], "default did not take the flip"

    w_all, v_all = np.linalg.eigh(lsym.toarray())
    assert np.abs(w_flip - w_all[:M]).max() <= 1e-10
    residual = lsym @ v_flip - v_flip * w_flip[None, :]
    assert np.abs(residual).max() <= 1e-9

    gap = w_all[M] - w_all[M - 1]
    if gap >= 1e-4:                        # the subspace is well defined only across a gap
        u = v_all[:, :M]
        sin_theta = np.linalg.norm(v_flip - u @ (u.T @ v_flip), 2)
        assert sin_theta <= 1e-8, f"largest principal angle {sin_theta:.2e} at gap {gap:.1e}"


@pytest.mark.parametrize("n", [600, 1200])
def test_disconnected_graphs_in_the_new_sparse_range_match_dense(n):
    """Between the new and the old crossover a disconnected graph now takes the per-component
    path, with most components small enough to be solved dense. The pooled bottom-m must still
    equal the whole-matrix spectrum, zero-mode multiplicity included."""
    w, lsym = _fold_laplacian(n, seed=n, noise=0.45)
    ncomp = _n_components(w)
    assert ncomp > 1
    got, vecs = S.smallest_eigpairs(lsym, M)
    dense = np.linalg.eigvalsh(lsym.toarray())[:M]
    assert int(np.sum(got < 1e-9)) == int(np.sum(dense < 1e-9)) == min(ncomp, M)
    assert np.abs(got - dense).max() <= 1e-10
    assert np.abs(lsym @ vecs - vecs * got[None, :]).max() <= 1e-9


@pytest.mark.parametrize("n,m,dense_expected", [(600, 150, True), (600, 400, True),
                                                 (1200, 177, False), (2048, 177, False)])
def test_high_order_requests_pick_the_cheaper_solver(monkeypatch, n, m, dense_expected):
    """The heat mixing probe asks for m = membranes+1. Once m >= n/4, dense eigh is used even
    above the crossover; below that ratio the flip runs. Both agree with the full spectrum."""
    _, lsym = _fold_laplacian(n, seed=n)
    calls = _eigsh_spy(monkeypatch)
    got, vecs = S.smallest_eigpairs(lsym, m)
    assert (calls == []) is dense_expected
    dense = np.linalg.eigvalsh(lsym.toarray())[:m]
    assert np.abs(got - dense).max() <= 1e-10
    assert np.abs(lsym @ vecs - vecs * got[None, :]).max() <= 1e-9


def test_below_the_crossover_stays_dense(monkeypatch):
    _, lsym = _fold_laplacian(S.DENSE_CROSSOVER, seed=1)
    calls = _eigsh_spy(monkeypatch)
    S.smallest_eigpairs(lsym, M)
    assert calls == [], "a graph at the crossover must be solved dense"


def _labels_with(monkeypatch, crossover, fn):
    real = S.smallest_eigpairs

    def forced(l_sym, m, dense_crossover=None, **arpack):
        # tol / ncv / maxiter pass through: the shipped former's ARPACK settings are
        # part of what this compares against dense eigh.
        return real(l_sym, m, dense_crossover=crossover, **arpack)

    monkeypatch.setattr(S, "smallest_eigpairs", forced)
    try:
        return fn()
    finally:
        monkeypatch.setattr(S, "smallest_eigpairs", real)


def test_membrane_partitions_do_not_depend_on_the_crossover(monkeypatch):
    """The end-to-end check: flat and recursive formation give identical labels whether every
    solve is dense or the shipped crossover sends the large parts to the flip."""
    n = 1500
    w, _ = _fold_laplacian(n, seed=7)
    ids = [f"n{i:05d}" for i in range(n)]

    def flat():
        return membrane.form_membranes(w, ids).labels.copy()

    def recursive():
        mset, _tree = membrane.form_membranes_recursive_flat(w, ids)
        return mset.labels.copy(), len(mset.membranes)

    flat_dense = _labels_with(monkeypatch, DENSE, flat)
    flat_shipped = _labels_with(monkeypatch, S.DENSE_CROSSOVER, flat)
    assert np.array_equal(flat_dense, flat_shipped)

    (rec_dense, leaves_dense) = _labels_with(monkeypatch, DENSE, recursive)
    (rec_shipped, leaves_shipped) = _labels_with(monkeypatch, S.DENSE_CROSSOVER, recursive)
    assert leaves_dense == leaves_shipped
    assert np.array_equal(rec_dense, rec_shipped)
