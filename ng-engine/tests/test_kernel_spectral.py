"""Eigensolver — dumbbell spectrum, dense/sparse agreement, determinism."""
import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine._kernel import laplacian as L
from cognition.ng_engine._kernel import spectral as S


@pytest.mark.parametrize("fallback", [False, True])
def test_dense_memory_limit_is_checked_before_materialization(monkeypatch, fallback):
    # One connected sparse chain, so the component split cannot reduce the problem.
    n = 43_246
    matrix = sp.diags([-np.ones(n-1), 2*np.ones(n), -np.ones(n-1)], [-1,0,1], format="csc")
    calls = []
    def failed_solver(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("force sparse solver failure")
    def forbidden(*args, **kwargs):
        pytest.fail("dense allocation happened before the working-set guard")
    monkeypatch.setenv("AUGENTA_DENSE_EIG_MAX_BYTES", str(256*1024**2))
    monkeypatch.setattr(S.spla, "eigsh", failed_solver)
    monkeypatch.setattr(sp.csc_matrix, "toarray", forbidden)
    with pytest.raises(S.SpectralMemoryLimit):
        S.smallest_eigpairs(matrix, 6, dense_crossover=256 if fallback else n)
    assert len(calls) == (3 if fallback else 0)


def test_guarded_dense_path_preserves_the_existing_result(monkeypatch):
    matrix = sp.csr_matrix([[1.,-1.],[-1.,1.]])
    expected = S.canonicalize(*np.linalg.eigh(matrix.toarray()))
    monkeypatch.setenv("AUGENTA_DENSE_EIG_MAX_BYTES", "1024")
    actual = S.smallest_eigpairs(matrix, 2)
    assert all(np.array_equal(a,b) for a,b in zip(expected,actual))


def dumbbell(eps=0.01):
    """Two triangles (K_3) joined by one weak bridge of weight eps.
    Combinatorial spectrum ~ {0, O(eps), 3, 3, 3, 3}."""
    a = np.zeros((6, 6))
    for (i, j) in [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]:
        a[i, j] = a[j, i] = 1.0
    a[2, 3] = a[3, 2] = eps  # the bridge
    return sp.csr_matrix(a)


def test_dumbbell_combinatorial_spectrum():
    lc = L.combinatorial(dumbbell(0.01)).toarray()
    ev = np.sort(np.linalg.eigvalsh(lc))
    assert abs(ev[0]) < 1e-9          # lambda_1 = 0
    assert ev[1] < 0.5                # lambda_2 small (the bottleneck)
    assert ev[2] > 2.0                # big spectral gap -> 2 membranes
    assert (ev[2] - ev[1]) > 1.5      # gap dominates


def test_dense_matches_shift_invert():
    w = dumbbell(0.02)
    lsym, _ = L.normalized_sym(w)
    vd, _ = S.smallest_eigpairs(lsym, m=4, dense_crossover=10_000)   # dense path
    vs, _ = S.smallest_eigpairs(lsym, m=4, dense_crossover=0)        # sparse shift-invert
    # Shift-invert targets the SMALLEST eigenvalues tightly; the upper modes of the
    # requested batch (here a near-degenerate cluster ~1.5) converge less tightly.
    assert np.allclose(vd[:2], vs[:2], atol=1e-7)   # the low end membranes use: exact
    assert np.allclose(vd, vs, atol=5e-3)           # full batch: close


def test_eigensolve_is_deterministic():
    lsym, _ = L.normalized_sym(dumbbell(0.03))
    v1, e1 = S.smallest_eigpairs(lsym, m=4, dense_crossover=10_000)
    v2, e2 = S.smallest_eigpairs(lsym, m=4, dense_crossover=10_000)
    assert np.array_equal(v1, v2)     # byte-identical eigenvalues
    assert np.array_equal(e1, e2)     # byte-identical (canonicalized) eigenvectors


def test_random_walk_zero_mode_is_constant():
    w = dumbbell(0.05)
    lsym, dis = L.normalized_sym(w)
    vals, phi = S.smallest_eigpairs(lsym, m=3, dense_crossover=10_000)
    psi = S.to_random_walk(phi, dis)
    # The lambda_1=0 random-walk eigenvector is constant across nodes.
    c = psi[:, 0]
    assert np.allclose(c, c[0], atol=1e-6)


# ------------------------------------------------------------------ the spectrum flip
# `smallest_eigpairs` tries `ub*I - L` with which="LM" BEFORE shift-invert, so it can reach the
# bottom of the spectrum without factorizing L. Its whole failure mode is silence: the try/except
# falls through to the factorizing path, so a broken flip is a pure slowdown with no error. These
# pin (a) that it is actually taken, and (b) that it agrees with dense eigh where it matters.

def _knn_laplacian(n, k=5, dim=24, seed=0):
    """A k-NN cosine Laplacian, the topology this engine's bond graph actually produces."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, dim))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    G = X @ X.T
    np.fill_diagonal(G, -np.inf)
    rows, cols, vals = [], [], []
    for i in range(n):
        for j in np.argpartition(-G[i], k)[:k]:
            wij = max(float(G[i, int(j)]), 0.0)
            if wij > 0:
                rows += [i, int(j)]
                cols += [int(j), i]
                vals += [wij, wij]
    w = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return L.normalized_sym(w.maximum(w.T))[0]


def _eigsh_spy(monkeypatch):
    """Record the kwargs of every ARPACK call `smallest_eigpairs` makes."""
    calls = []
    real = S.spla.eigsh

    def spy(a, **kw):
        calls.append(kw)
        return real(a, **kw)

    monkeypatch.setattr(S.spla, "eigsh", spy)
    return calls


@pytest.mark.parametrize("as_sparse_array", [False, True])
def test_spectrum_flip_is_taken_and_never_factorizes(monkeypatch, as_sparse_array):
    """REGRESSION: the Gershgorin bound must be computed with an API that works for BOTH
    scipy sparse matrices and sparse ARRAYS. `.A1` exists only on the np.matrix an spmatrix
    sums to; on a `csr_array` it is an AttributeError, and the bare `except` would swallow it
    and silently revert every fold to the shift-invert path the flip exists to avoid."""
    lsym = _knn_laplacian(400)
    if as_sparse_array:
        lsym = sp.csr_array(lsym)
    calls = _eigsh_spy(monkeypatch)
    w, v = S.smallest_eigpairs(lsym, m=6, dense_crossover=0)
    assert len(calls) == 1, "the flip did not converge on the first try"
    assert "sigma" not in calls[0], "fell through to shift-invert: L was factorized"
    assert w[0] == 0.0 and np.all(np.diff(w) >= 0)     # ascending, zero mode clamped to exactly 0


def test_membrane_arpack_settings_match_dense_eigh():
    """The former's ARPACK settings (tol 1e-8, a 40-vector basis) still land on dense
    eigh's eigenpairs to well inside what PCCA+ and the eigengap test read; `ncv` is clamped to
    [2m+1, n], so a basis narrower than the request or wider than the graph is still valid."""
    from cognition.ng_engine.membrane import MEMBRANE_EIG_NCV, MEMBRANE_EIG_TOL
    lsym = _knn_laplacian(600, seed=11)
    m = 11
    wd, vd = S.smallest_eigpairs(lsym, m, dense_crossover=10_000)
    wf, vf = S.smallest_eigpairs(lsym, m, dense_crossover=0, tol=MEMBRANE_EIG_TOL,
                                 ncv=MEMBRANE_EIG_NCV)
    assert np.allclose(wf, wd, atol=1e-8, rtol=0)
    assert np.abs(np.abs((vd.T @ vf).diagonal()) - 1.0).max() < 1e-6
    for ncv in (3, 10_000):                                   # below 2m+1, above n
        wc, _ = S.smallest_eigpairs(lsym, m, dense_crossover=0, ncv=ncv)
        assert np.allclose(wc, wd, atol=1e-10, rtol=0)


def test_spectrum_flip_matches_dense_eigh():
    """The flip and dense eigh are the same eigenproblem; only the route differs."""
    lsym = _knn_laplacian(400, seed=3)
    m = 6
    wf, vf = S.smallest_eigpairs(lsym, m, dense_crossover=0)        # flip
    wd, vd = S.smallest_eigpairs(lsym, m, dense_crossover=10_000)   # dense eigh
    assert np.allclose(wf, wd, atol=1e-10, rtol=0)
    assert np.all(wf >= 0.0), "a PSD Laplacian must not come back with negative eigenvalues"
    # The eigenvectors solve L v = lambda v for L itself, not just for the flipped matrix.
    residual = lsym @ vf - vf * wf[None, :]
    assert np.abs(residual).max() < 1e-9
    # ...and they are the same vectors dense eigh finds, after canonicalization.
    assert np.abs(np.abs((vd.T @ vf).diagonal()) - 1.0).max() < 1e-6


# COVERED NOW. This block previously recorded an uncovered defect: on a graph with SEVERAL
# disconnected components the flip under-resolved the degenerate zero block and returned fewer
# zero modes than there are components, substituting the next distinct eigenvalue -- 5 zeros then
# 0.15306886 on `block_diag([_knn_laplacian(120, seed=s) for s in range(6)])`, an absolute error
# of 1.5e-01. It did not raise, and each returned pair was a genuine eigenpair of L (residual
# 1.7e-15), so neither the `except` ladder nor a residual check could see it: a wrong SET, not a
# wrong value.
#
# The cause was not the flip. A Krylov method started from one v0 recovers at most one direction
# per DISTINCT eigenvalue, so no rung of the sparse ladder can resolve a c-dimensional null space
# -- shift-invert misses it too, at any shift (see `test_ng_heat.py`). `smallest_eigpairs` now
# dispatches per connected component, which makes every block's null space 1-D, and the flip is
# correct inside a block. The multiplicity is asserted against ground truth below rather than
# spot-checked, because 6 x 300 passes while 6 x 120 fails and a single size proves nothing.

def _block_diag_laplacian(sizes):
    """Independent k-NN Laplacians side by side: exactly `len(sizes)` connected components."""
    return sp.block_diag([_knn_laplacian(n, seed=i) for i, n in enumerate(sizes)], format="csr")


@pytest.mark.parametrize("sizes", [
    [120] * 6,      # n=720  -- the case that returned 5 zeros for 6 components
    [300] * 6,      # n=1800 -- passed even when broken; included so it cannot be mistaken for the proof
    [200] * 3,      # n=600
    [80] * 12,      # n=960  -- returned 5 zeros where the true bottom 8 are ALL zero
])
def test_disconnected_null_space_multiplicity_is_exact_on_the_sparse_ladder(sizes):
    lsym = _block_diag_laplacian(sizes)
    m = 8
    dense = np.sort(np.linalg.eigvalsh(lsym.toarray()))[:m]
    got, vecs = S.smallest_eigpairs(lsym, m, dense_crossover=0)      # force the sparse ladder
    n_zero_true = int(np.sum(dense < 1e-9))
    assert int(np.sum(got < 1e-9)) == n_zero_true, (
        f"{len(sizes)} components: expected {n_zero_true} zero modes, got {int(np.sum(got < 1e-9))}")
    assert np.abs(got - dense).max() < 1e-10
    residual = lsym @ vecs - vecs * got[None, :]
    assert np.abs(residual).max() < 1e-9


def test_disconnected_solve_is_reached_through_the_public_default_too():
    """The parametrized test forces `dense_crossover=0`. This one uses a graph big enough that
    the shipped default (`S.DENSE_CROSSOVER`) takes the sparse path on its own, so the coverage
    does not depend on a test-only argument. 600-node blocks also exceed the default, so each
    component is itself solved by ARPACK rather than falling back to dense per block."""
    lsym = _block_diag_laplacian([600] * 5)                        # n = 3000
    assert lsym.shape[0] > S.DENSE_CROSSOVER and 600 > S.DENSE_CROSSOVER
    m = 8
    dense = np.sort(np.linalg.eigvalsh(lsym.toarray()))[:m]
    got, _ = S.smallest_eigpairs(lsym, m)                             # shipped default
    assert int(np.sum(got < 1e-9)) == int(np.sum(dense < 1e-9)) == 5
    assert np.abs(got - dense).max() < 1e-10


def test_spectrum_flip_falls_through_on_failure(monkeypatch):
    """A flip that raises must not take the whole solve down with it -- shift-invert still runs."""
    lsym = _knn_laplacian(400, seed=5)
    expected, _ = S.smallest_eigpairs(lsym, m=6, dense_crossover=10_000)
    real = S.spla.eigsh
    seen = []

    def flaky(a, **kw):
        seen.append(kw)
        if "sigma" not in kw:                      # the flip attempt
            raise RuntimeError("synthetic ARPACK failure")
        return real(a, **kw)

    monkeypatch.setattr(S.spla, "eigsh", flaky)
    w, _ = S.smallest_eigpairs(lsym, m=6, dense_crossover=0)
    assert len(seen) == 2 and "sigma" in seen[1], "the shift-invert fallback did not run"
    assert np.allclose(w, expected, atol=1e-10, rtol=0)
