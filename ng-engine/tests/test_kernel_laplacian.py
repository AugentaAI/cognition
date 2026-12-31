"""Laplacian — analytic spectra and structural invariants."""
import numpy as np
import scipy.sparse as sp

from cognition.ng_engine._kernel import laplacian as L


def _csr(dense):
    return sp.csr_matrix(np.asarray(dense, dtype=float))


def complete_graph(n):
    a = np.ones((n, n)) - np.eye(n)
    return _csr(a)


def test_combinatorial_row_sums_zero():
    w = complete_graph(5)
    lc = L.combinatorial(w).toarray()
    assert np.allclose(lc.sum(axis=1), 0.0)
    assert np.allclose(lc, lc.T)


def test_complete_graph_combinatorial_spectrum():
    # K_n combinatorial Laplacian eigenvalues: 0 (once), n (mult n-1).
    n = 6
    lc = L.combinatorial(complete_graph(n)).toarray()
    ev = np.sort(np.linalg.eigvalsh(lc))
    assert abs(ev[0]) < 1e-9
    assert np.allclose(ev[1:], n, atol=1e-7)


def test_lsym_psd_and_zero_eigenvalue():
    w = complete_graph(7)
    lsym, dis = L.normalized_sym(w)
    ev = np.linalg.eigvalsh(lsym.toarray())
    assert ev.min() > -1e-8          # PSD
    assert abs(ev.min()) < 1e-7      # has a 0 eigenvalue
    assert np.allclose(lsym.toarray(), lsym.toarray().T)


def test_degree_vector():
    w = complete_graph(4)            # every node degree 3
    assert np.allclose(L.degrees(w), 3.0)
