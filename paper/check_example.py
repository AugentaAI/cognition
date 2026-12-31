"""Reproduce the analytic example and check the archived NG partition and heat kernels.

From the repository root in an isolated Python 3.14 environment, run
    python -m pip install ./at-classifier ./llm-transport ./ng-engine
    python paper/check_example.py
The check itself needs neither API calls nor a text corpus.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in sorted(root.glob("*/src"))]
from cognition.ng_engine.heat import HeatKernel
from cognition.ng_engine.membrane import form_membranes_recursive_flat
from cognition.ng_engine._kernel.membrane_topology import auto_num_membranes


def check_irregular_graph():
    """Check the column convention on a path whose degrees are not constant."""
    graph = csr_matrix([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
    kernel = HeatKernel(graph)
    center = np.array([0., 1., 0.])
    for t in (0., 0.25, 1., 5.):
        # Without decay the center mass obeys p' = 1 - 2p, p(0) = 1.
        p = (1 + np.exp(-2 * t)) / 2
        target = np.array([(1 - p) / 2, p, (1 - p) / 2])
        observed = kernel.propagate(center.copy(), t)
        np.testing.assert_allclose(observed, target, atol=1e-7, rtol=0)
    print("irregular path: mass and degree normalization agree at four times")


def main():
    check_irregular_graph()
    eye = np.eye(4)
    within = 0.6 * (np.ones((4, 4)) - eye)
    cross = 0.2 * eye
    w = np.block([[within, cross], [cross, within]])
    gram = np.eye(8) + w
    vectors = np.linalg.cholesky(gram)
    np.testing.assert_allclose(vectors @ vectors.T, gram, atol=1e-12)
    np.testing.assert_allclose(w.sum(axis=1), 2)
    lam = np.linalg.eigvalsh(np.eye(8) - w / 2)
    np.testing.assert_allclose(lam, [0, .2, 1.2, 1.2, 1.2, 1.4, 1.4, 1.4], atol=1e-12)
    print("spectrum", np.round(lam, 6))
    ids = list("abcdefgh")
    graph = csr_matrix(w)
    flat, _ = form_membranes_recursive_flat(graph, ids)
    sets = {frozenset(m.member_ids) for m in flat.membranes}
    assert sets == {frozenset(ids[:4]), frozenset(ids[4:])}
    for m in flat.membranes:
        np.testing.assert_allclose(m.permeability, .1)
        np.testing.assert_allclose(m.strength, np.log(5) / .15)
        print("leaf", sorted(m.member_ids), "conductance", m.permeability, "strength", m.strength)
    kernel = HeatKernel(graph)
    for t in (0, 1, 5, 10, 20):
        h = kernel.propagate(np.eye(8)[0], t)
        share = (1 + np.exp(-.2 * t)) / 2
        np.testing.assert_allclose(h.sum(), 1, atol=1e-7, rtol=0)
        np.testing.assert_allclose(h[:4].sum(), share, atol=1e-7, rtol=0)
        print(f"t={t:2}  share={share:.6f}  kernel={h[:4].sum():.6f}")
    # Two disjoint degree-one K4 graphs. Within each, increase the two edges
    # of a perfect matching by eps and reduce the other four by eps/2.
    # Supply the analytic spectra to avoid extra roundoff from an eigensolve.
    repeated = np.array([0., 0.] + [4 / 3] * 6)
    perturbed = repeated.copy()
    eps = 1e-12
    perturbed[2:4] -= 2 * eps
    perturbed[4:] += eps
    k = [auto_num_membranes(v, 10) for v in (repeated, perturbed)]
    assert k == [1, 2]
    print("gap rule, exact vs perturbed", k)


if __name__ == "__main__":
    main()
