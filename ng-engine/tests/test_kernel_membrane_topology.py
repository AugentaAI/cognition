"""NG kernel: membranes — eigengap selection, PCCA+ recovery, permeability."""
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

from cognition.ng_engine._kernel import membrane_topology as B
from cognition.ng_engine._kernel import laplacian as L
from cognition.ng_engine._kernel import spectral as S


def dumbbell(eps=0.02):
    a = np.zeros((6, 6))
    for (i, j) in [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]:
        a[i, j] = a[j, i] = 1.0
    a[2, 3] = a[3, 2] = eps
    return sp.csr_matrix(a)


def three_blocks(inter=0.02):
    """3 cliques of 8 nodes (weight 1) with weak inter-block bridges (weight `inter`)."""
    n, b = 24, 8
    a = np.zeros((n, n))
    for g in range(3):
        s = g * b
        for i in range(s, s + b):
            for j in range(i + 1, s + b):
                a[i, j] = a[j, i] = 1.0
    # one weak bridge between consecutive blocks
    for (i, j) in [(7, 8), (15, 16), (23, 0)]:
        a[i, j] = a[j, i] = inter
    labels = np.array([g for g in range(3) for _ in range(b)])
    return sp.csr_matrix(a), labels


def _spectrum(w, m):
    lsym, dis = L.normalized_sym(w)
    vals, phi = S.smallest_eigpairs(lsym, m=m, dense_crossover=10_000)
    psi = S.to_random_walk(phi, dis)
    return vals, psi


def test_pcca_splits_dumbbell_cleanly():
    vals, psi = _spectrum(dumbbell(0.02), m=6)
    chi = B.pcca_plus(psi, 2)
    lab = B.hard_labels(chi)
    # the two triangles must land in different membranes, each internally consistent
    assert lab[0] == lab[1] == lab[2]
    assert lab[3] == lab[4] == lab[5]
    assert lab[0] != lab[3]
    # soft membership is a valid distribution
    assert np.all(chi >= -1e-9) and np.allclose(chi.sum(axis=1), 1.0)


def test_pcca_recovers_three_blocks():
    w, true = three_blocks(0.02)
    vals, psi = _spectrum(w, m=8)
    m = B.auto_num_membranes(vals, kmax=7)
    assert m == 3
    chi = B.pcca_plus(psi, 3)
    lab = B.hard_labels(chi)
    assert adjusted_rand_score(true, lab) == 1.0


def test_true_membrane_has_low_permeability():
    w = dumbbell(0.02)
    true = np.array([0, 0, 0, 1, 1, 1])
    phi = B.permeability(w, true, 0)
    assert phi < 0.05            # a real membrane barely leaks


def test_auto_num_membranes_matches_structure():
    # dumbbell -> 2, three weakly-bridged blocks -> 3 (deterministic, no hand-set m)
    vals2, _ = _spectrum(dumbbell(0.02), m=6)
    assert B.auto_num_membranes(vals2, kmax=5) == 2
    w3, _ = three_blocks(0.02)
    vals3, _ = _spectrum(w3, m=8)
    assert B.auto_num_membranes(vals3, kmax=7) == 3


def test_auto_num_membranes_returns_one_when_no_gap():
    # a near-uniform spectrum (no real gap) -> the prominence floor returns a single membrane
    vals = np.array([0.0, 0.90, 0.92, 0.94, 0.96, 0.98])
    assert B.auto_num_membranes(vals, kmax=5) == 1


def test_auto_num_membranes_respects_components():
    # two exactly-zero eigenvalues == two connected components -> 2 membranes
    vals = np.array([0.0, 0.0, 0.55, 0.6, 0.7])
    assert B.auto_num_membranes(vals, kmax=4) == 2


def test_auto_num_membranes_is_deterministic():
    vals, _ = _spectrum(three_blocks(0.02)[0], m=8)
    assert B.auto_num_membranes(vals, kmax=7) == B.auto_num_membranes(vals, kmax=7)


def test_chi_floor_holds_out_low_confidence_nodes():
    # rows: two confident (max>=0.9), one ambiguous (max=0.5)
    chi = np.array([[0.95, 0.05], [0.10, 0.90], [0.50, 0.50]])
    assert list(B.hard_labels(chi, chi_floor=0.0)) == [0, 1, 0]      # off: argmax, no -1
    assert list(B.hard_labels(chi, chi_floor=0.6)) == [0, 1, -1]     # ambiguous held out
    assert list(B.hard_labels(chi, chi_floor=0.99)) == [-1, -1, -1]  # nothing clears 0.99
