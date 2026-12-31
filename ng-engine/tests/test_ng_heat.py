"""Tests for cognition/ng_engine/heat.py — the NG mathematical core.

Pins down every claim in the module docstring:
  semigroup law, exact heat conservation (incl. isolated nodes / disconnected
  components), nonnegativity at extreme times, degree-proportional equilibrium,
  inert isolated nodes, the permeability-is-the-initial-escape-rate identity,
  measured membrane retention, HeatField decay/alignment semantics, the lazily
  resolved partial spectrum's width, and HeatKernel numerical edge cases
  (n=0/1/2, all-isolated, duplicate rows).

The retention tests below are MEASUREMENTS, not Cheeger corollaries: `test_cheeger_*`
are historical names for the wall-quality probe. The only theorem about a single
membrane's leak is the t=0 escape-rate identity, pinned by
`test_permeability_is_the_initial_escape_rate`.

All data is synthetic and deterministic (fixed seeds, explicit times).
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine.heat import (
    HeatField,
    HeatKernel,
    membrane_heat,
    membrane_retention,
    normalized_laplacian_sym,
)
from cognition.ng_engine._kernel.membrane_topology import permeability
from cognition.ng_engine._kernel.spectral import DENSE_CROSSOVER
from cognition.ng_engine.synthetic import planted_nodes


# ---------------------------------------------------------------------------
# graph builders (deterministic)
# ---------------------------------------------------------------------------

def planted_W(seed: int = 11, n_membranes: int = 3, per: int = 8, dim: int = 24):
    """Cosine-similarity bond graph over planted exp-node embeddings.

    Negative similarities are clipped to 0 and the diagonal is zeroed, giving a
    symmetric nonnegative W with strong within-membrane bonds and weak
    between-membrane bonds. Also returns the planted membrane labels.
    """
    nodes, gt = planted_nodes(n_membranes=n_membranes, per_membrane=per,
                              dim=dim, seed=seed)
    # float64 like the engine's bond weights: node embeddings are float32 (EMBEDDING_DTYPE), and a
    # float32 W would put this test's own degree vector at float32 precision.
    E = np.stack([n.embedding for n in nodes]).astype(np.float64)
    W = np.clip(E @ E.T, 0.0, None)
    np.fill_diagonal(W, 0.0)
    W = 0.5 * (W + W.T)
    labels = np.array([gt[n.node_id] for n in nodes])
    return sp.csr_matrix(W), labels


def block_W(sizes, within: float = 1.0, bridges=()):
    """Block graph: complete graph of weight `within` inside each block, plus
    explicit symmetric bridge edges (i, j, w) between blocks."""
    n = sum(sizes)
    W = np.zeros((n, n))
    start = 0
    labels = np.zeros(n, dtype=int)
    for b, s in enumerate(sizes):
        blk = slice(start, start + s)
        W[blk, blk] = within
        labels[blk] = b
        start += s
    np.fill_diagonal(W, 0.0)
    for i, j, w in bridges:
        W[i, j] = w
        W[j, i] = w
    return sp.csr_matrix(W), labels


def rng_nonneg(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.1, 2.0, size=n)


def assert_finite(a):
    a = np.asarray(a, dtype=np.float64)
    assert np.isfinite(a).all(), "NaN/Inf leaked out of the heat kernel"


# ---------------------------------------------------------------------------
# SEMIGROUP
# ---------------------------------------------------------------------------

def test_semigroup_law_on_planted_graph():
    """propagate(rho, s+t) == propagate(propagate(rho, s), t): e^{-(s+t)L} = e^{-tL} e^{-sL}."""
    W, _ = planted_W(seed=11)
    k = HeatKernel(W)
    rho0 = rng_nonneg(k.n, seed=42)
    for s, t in [(0.1, 0.1), (0.5, 2.0), (3.0, 0.25), (10.0, 10.0)]:
        one_shot = k.propagate(rho0, s + t)
        two_step = k.propagate(k.propagate(rho0, s), t)
        np.testing.assert_allclose(two_step, one_shot, atol=1e-9, rtol=0)


def test_semigroup_law_with_zero_time_leg():
    """propagate(rho, 0) is the identity, so it composes trivially in the semigroup."""
    W, _ = planted_W(seed=7, n_membranes=2, per=5, dim=8)
    k = HeatKernel(W)
    rho0 = rng_nonneg(k.n, seed=1)
    np.testing.assert_array_equal(k.propagate(rho0, 0.0), rho0)
    np.testing.assert_allclose(
        k.propagate(k.propagate(rho0, 0.0), 1.5), k.propagate(rho0, 1.5),
        atol=1e-9, rtol=0)


# ---------------------------------------------------------------------------
# CONSERVATION
# ---------------------------------------------------------------------------

def test_conservation_on_connected_planted_graph():
    """1^T rho(t) == 1^T rho(0) for many t: diffusion redistributes, never removes."""
    W, _ = planted_W(seed=11)
    k = HeatKernel(W)
    rho0 = rng_nonneg(k.n, seed=3)
    total0 = rho0.sum()
    for t in [1e-3, 0.1, 1.0, 5.0, 25.0, 200.0, 1e4]:
        rho = k.propagate(rho0, t)
        assert_finite(rho)
        assert abs(rho.sum() - total0) < 1e-9


def test_conservation_with_isolated_nodes_and_components():
    """Mass is conserved globally AND per connected component (isolated nodes included):
    heat cannot cross between components, and isolated nodes hold theirs."""
    # component A: nodes 0-3 (complete), component B: nodes 4-6 (path), iso: 7, 8
    W = np.zeros((9, 9))
    W[0:4, 0:4] = 1.0
    np.fill_diagonal(W, 0.0)
    for i, j in [(4, 5), (5, 6)]:
        W[i, j] = W[j, i] = 0.7
    k = HeatKernel(sp.csr_matrix(W))
    rho0 = rng_nonneg(9, seed=8)
    comps = [np.arange(0, 4), np.arange(4, 7), np.array([7]), np.array([8])]
    for t in [0.05, 0.5, 3.0, 40.0, 1e3]:
        rho = k.propagate(rho0, t)
        assert_finite(rho)
        assert abs(rho.sum() - rho0.sum()) < 1e-9
        for comp in comps:
            assert abs(rho[comp].sum() - rho0[comp].sum()) < 1e-9


# ---------------------------------------------------------------------------
# NONNEGATIVITY
# ---------------------------------------------------------------------------

def test_nonnegativity_across_time_scales():
    """Random nonnegative rho0 stays >= -1e-12 for t up to 1e6, with no NaN/Inf:
    -L is Metzler so e^{-tL} is nonnegativity-preserving; huge t must not blow up."""
    W, _ = planted_W(seed=23)
    k = HeatKernel(W)
    for seed in (0, 1, 2):
        rho0 = np.random.default_rng(seed).uniform(0.0, 1.0, size=k.n)
        for t in [0.01, 1.0, 10.0, 1e3, _T_LONG]:
            rho = k.propagate(rho0, t)
            assert_finite(rho)
            assert rho.min() >= -1e-12


def test_nonnegativity_of_impulse_response():
    """A unit impulse (worst case for eigh ringing) never goes below -1e-12."""
    W, _ = planted_W(seed=5, n_membranes=2, per=10, dim=16)
    k = HeatKernel(W)
    rho0 = k.impulse(0, 1.0)
    for t in [0.01, 0.3, 1.0, 10.0, 1e3, _T_LONG]:
        rho = k.propagate(rho0, t)
        assert_finite(rho)
        assert rho.min() >= -1e-12


# ---------------------------------------------------------------------------
# EQUILIBRIUM
# ---------------------------------------------------------------------------

def test_equilibrium_is_degree_proportional():
    """Within one connected component, rho(t -> inf) -> d * (total mass / sum(d)):
    the stationary measure of the random-walk semigroup is degree-proportional."""
    W, _ = planted_W(seed=11)
    k = HeatKernel(W)
    assert k.spectral_gap > 0  # connected: unique equilibrium
    d = np.asarray(sp.csr_matrix(W).sum(axis=1)).ravel()
    rho0 = rng_nonneg(k.n, seed=17)
    expected = d * (rho0.sum() / d.sum())
    t_inf = 200.0 / k.spectral_gap
    np.testing.assert_allclose(k.propagate(rho0, t_inf), expected, atol=1e-9, rtol=0)


def test_equilibrium_per_component():
    """In a disconnected graph, each component reaches its OWN degree-proportional
    equilibrium using only the mass that started inside it."""
    W, _ = block_W([5, 4], within=1.0, bridges=())  # two sealed blocks
    k = HeatKernel(W)
    d = np.asarray(sp.csr_matrix(W).sum(axis=1)).ravel()
    rho0 = rng_nonneg(9, seed=19)
    rho = k.propagate(rho0, _T_LONG)
    for comp in (np.arange(0, 5), np.arange(5, 9)):
        expected = d[comp] * (rho0[comp].sum() / d[comp].sum())
        np.testing.assert_allclose(rho[comp], expected, atol=1e-9, rtol=0)


# ---------------------------------------------------------------------------
# ISOLATED NODES
# ---------------------------------------------------------------------------

def test_isolated_node_is_inert_under_propagate():
    """Heat on a degree-0 node neither diffuses nor leaks under propagate, any t."""
    # 4-clique plus one isolated node (index 4)
    W = np.zeros((5, 5))
    W[0:4, 0:4] = 1.0
    np.fill_diagonal(W, 0.0)
    k = HeatKernel(sp.csr_matrix(W))
    rho0 = k.impulse(4, 3.5)
    for t in [1e-6, 0.01, 1.0, 100.0, _T_LONG]:
        rho = k.propagate(rho0, t)
        assert_finite(rho)
        assert rho[4] == pytest.approx(3.5, abs=1e-9)
        assert abs(rho[:4]).max() < 1e-9


def test_isolated_node_laplacian_rows_zeroed():
    """normalized_laplacian_sym zeroes isolated rows/cols instead of L_ii = 1."""
    W = np.zeros((3, 3))
    W[0, 1] = W[1, 0] = 2.0
    L = normalized_laplacian_sym(sp.csr_matrix(W))
    assert_finite(L)
    assert np.array_equal(L[2, :], np.zeros(3))
    assert np.array_equal(L[:, 2], np.zeros(3))
    np.testing.assert_allclose(L, L.T, atol=0)


# ---------------------------------------------------------------------------
# CHEEGER TRAPPING
# ---------------------------------------------------------------------------

def _three_block_kernel():
    """3 planted blocks of 6: X (0-5) sealed, Y (6-11) and Z (12-17) share weak
    bridge edges through boundary nodes 11 and 12."""
    W, labels = block_W(
        [6, 6, 6], within=1.0,
        bridges=[(11, 12, 0.25), (10, 12, 0.25), (11, 13, 0.25)])
    return HeatKernel(W), labels


def test_cheeger_sealed_block_retains_more_than_bridged():
    """A sealed membrane (phi = 0) retains a unit impulse fully; a bridged membrane
    (phi > 0) leaks — sealed retention > bridged retention at every matched t > 0."""
    k, labels = _three_block_kernel()
    t_grid = [0.1, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0]
    sealed = membrane_retention(k, labels, source=0, t_grid=t_grid)   # deep in X
    bridged = membrane_retention(k, labels, source=6, t_grid=t_grid)  # deep in Y
    for rs, rb in zip(sealed, bridged):
        assert rs == pytest.approx(1.0, abs=1e-9)   # sealed: heat cannot escape
        assert rs > rb + 1e-6                       # strictly better wall
    # bridged block still holds a majority share early (trap, not sieve)
    assert bridged[0] > 0.9


def test_cheeger_retention_monotone_nonincreasing():
    """membrane_retention of an impulse is monotonically non-increasing in t
    (1e-9 slack): heat only ever leaks out toward global equilibrium."""
    k, labels = _three_block_kernel()
    t_grid = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 50.0, 200.0]
    for source in (0, 6, 12):
        r = membrane_retention(k, labels, source=source, t_grid=t_grid)
        assert r[0] == pytest.approx(1.0, abs=1e-12)  # all heat starts inside
        for a, b in zip(r, r[1:]):
            assert b <= a + 1e-9


def test_cheeger_weaker_bridge_traps_longer():
    """Lowering permeability (bridge weight) strictly increases retention at
    matched t — membrane strength ~ 1/phi."""
    t_grid = [0.5, 2.0, 8.0]
    W_hi, labels = block_W([6, 6], within=1.0, bridges=[(5, 6, 0.8), (4, 7, 0.8)])
    W_lo, _ = block_W([6, 6], within=1.0, bridges=[(5, 6, 0.05), (4, 7, 0.05)])
    r_hi = membrane_retention(HeatKernel(W_hi), labels, source=0, t_grid=t_grid)
    r_lo = membrane_retention(HeatKernel(W_lo), labels, source=0, t_grid=t_grid)
    for lo, hi in zip(r_lo, r_hi):
        assert lo > hi + 1e-6


def test_spectral_gap_orders_with_permeability():
    """spectral_gap shrinks as the bottleneck weakens, and is ~0 for a disconnected graph.
    Cheeger reads h_G^2/2 <= lambda_2 <= 2*h_G over the graph's Cheeger CONSTANT
    h_G = min_S phi(S) — not an arbitrary cut. It applies here only because these graphs
    are two equal blocks, so the planted split IS the minimizing cut."""
    W_sealed, _ = block_W([5, 5], within=1.0, bridges=())
    W_weak, _ = block_W([5, 5], within=1.0, bridges=[(4, 5, 0.05)])
    W_strong, _ = block_W([5, 5], within=1.0, bridges=[(4, 5, 1.0), (3, 6, 1.0)])
    g_sealed = HeatKernel(W_sealed).spectral_gap
    g_weak = HeatKernel(W_weak).spectral_gap
    g_strong = HeatKernel(W_strong).spectral_gap
    assert g_sealed < 1e-9
    assert g_sealed < g_weak < g_strong


def test_eigenvalues_resolve_past_the_default_lazy_width():
    """`eigenvalues(count)` widens the lazy resolve; a fixed cap would be an IndexError.

    The spectrum is resolved lazily and PARTIALLY (`_LAZY_EIGS` wide by default), and the
    pipeline's intra-membrane mixing probe indexes it by the MEMBRANE COUNT — bounded by `kmax`,
    which is configuration and is not a bound
    at all on the recursive fold's flat membrane count. So a caller must be able to ask for
    lambda_m beyond the default width, and get the same value the default resolve would give
    for the indices they overlap on.
    """
    W, _ = block_W([6] * 10, within=1.0,
                   bridges=[(6 * b + 5, 6 * (b + 1), 0.02) for b in range(9)])
    k = HeatKernel(W)
    assert k.n == 60
    narrow = k.vals.copy()
    assert narrow.size == 32                              # the default lazy width

    wide = k.eigenvalues(45)
    assert wide.size == 45                                # widened on demand, not clamped to 32
    assert np.isfinite(wide[44])                          # indexable past 32: no IndexError
    np.testing.assert_allclose(wide[:32], narrow, atol=1e-12, rtol=0)   # low end unperturbed
    assert np.all(np.diff(wide) >= -1e-12)                # still ascending
    assert float(wide[0]) == pytest.approx(0.0, abs=1e-9)  # lambda_1 = 0 on a connected graph
    assert k.vals.size == 32           # a wider resolve does not widen what `vals` reports back

    # Never wider than n, and a fresh kernel answers a wide request without a narrow one first.
    assert HeatKernel(W).eigenvalues(10_000).size == 60


def test_mixing_probe_survives_a_membrane_count_past_the_lazy_width():
    """The pipeline's `kernel.eigenvalues(m + 1)[m]` probe holds for m >= _LAZY_EIGS.

    Reproduces the shape of `pipeline.consolidate`'s probe directly, because the config that
    reaches it (kmax >= 32, or any recursive fold) is not exercised by the default NGConfig.
    """
    W, _ = block_W([4] * 12, within=1.0,
                   bridges=[(4 * b + 3, 4 * (b + 1), 0.02) for b in range(11)])
    k = HeatKernel(W)
    assert k.n == 48

    # The hazard being pinned, on a kernel that has only ever been asked for the default width:
    # `vals[m]` does NOT reach a membrane count past it. This is why the probe asks by width.
    with pytest.raises(IndexError):
        _ = k.vals[40]

    for m in (10, 31, 32, 40, k.n - 1):
        lam = (float(k.eigenvalues(m + 1)[min(m, k.n - 1)]) if k.n > m else k.spectral_gap)
        assert np.isfinite(lam) and lam >= 0.0


def test_all_isolated_graph_skips_the_expansion_and_stays_exact():
    """W = 0: the propagator is exactly the identity, so the Chebyshev expansion is skipped.

    The short-circuit is behaviour-preserving by construction — the isolated-node restoration
    would discard the whole expansion — and it is what keeps a large-t call on an inert graph
    from spending ceil(t / _CHEB_T_STEP) split factors to compute a discarded vector.
    """
    n = 5
    k = HeatKernel(sp.csr_matrix((n, n)))
    rho0 = rng_nonneg(n, seed=7)

    def _boom(*a, **kw):
        raise AssertionError("the Chebyshev expansion ran on a fully inert graph")

    k._cheb_step = _boom
    for t in [0.01, 1.0, _T_LONG]:
        # Exact, not approximate: d^{-1/2} = d^{1/2} = 1 on an inert node, so the two cancel.
        np.testing.assert_allclose(k.propagate(rho0, t), rho0, atol=0.0, rtol=0.0)


def test_permeability_is_the_initial_escape_rate():
    """The one theorem about a SINGLE membrane's leak: started from the degree profile on S,
    the retained mass R(t) = sum_{i in S} rho_i(t) satisfies R(0) = 1 and
    dR/dt|_0 = -w(dS)/vol(S) = -phi(S) exactly when S is the smaller side, with w(dS) the cut
    weight (the total weight of the cut-set dS) — no constant, no inequality. Pinned against
    the shipped propagator by forward difference; the Taylor remainder is O(t), so
    |(R(t)-1)/t + phi| shrinks linearly in t and stays well inside the 5t slack asserted here.
    """
    W, labels = block_W([5, 5], within=1.0, bridges=[(4, 5, 1.0), (3, 6, 1.0)])
    kernel = HeatKernel(W)
    Wd = W.toarray()
    d = Wd.sum(axis=1)
    inside = labels == 0

    # phi(S) straight from the definition, and the shipped permeability() must agree.
    vol_s, vol_c = float(d[inside].sum()), float(d[~inside].sum())
    assert vol_s <= vol_c                            # the theorem's hypothesis: S is the smaller side
    cut_weight = float(Wd[np.ix_(inside, ~inside)].sum())
    phi = cut_weight / vol_s
    assert permeability(W, labels, 0) == pytest.approx(phi, rel=1e-12)

    rho0 = np.where(inside, d / vol_s, 0.0)          # the degree profile on S, total mass 1
    assert rho0.sum() == pytest.approx(1.0, abs=1e-12)
    assert kernel.propagate(rho0, 0.0)[inside].sum() == pytest.approx(1.0, abs=1e-12)

    errors = []
    for t in (1e-3, 1e-4, 1e-5):
        retained = float(kernel.propagate(rho0, t)[inside].sum())
        rate = (retained - 1.0) / t                   # -> -phi(S) as t -> 0
        assert rate == pytest.approx(-phi, abs=5.0 * t)
        errors.append(abs(rate + phi))
    # first-order convergence: shrinking t by 10x shrinks the error (not a plateau at a bias)
    for coarse, fine in zip(errors, errors[1:]):
        assert fine < coarse


# ---------------------------------------------------------------------------
# HeatField
# ---------------------------------------------------------------------------

def test_heatfield_pure_decay_is_exact_halflife():
    """With diffusion_rate=0, evolve applies exactly h * 2^{-dt/half_life}."""
    f = HeatField(4, half_life_days=30.0, diffusion_rate=0.0)
    for i, a in enumerate([1.0, 0.5, 2.0, 0.25]):
        f.inject(i, a)
    h0 = f.h.copy()
    W, _ = block_W([2, 2], within=1.0, bridges=())
    kernel = HeatKernel(W)  # present but must be ignored at diffusion_rate=0
    f.evolve(7.5, kernel)
    np.testing.assert_array_equal(f.h, h0 * 2.0 ** (-7.5 / 30.0))
    # half-life sanity: after exactly one half-life, total halves
    f2 = HeatField(1, half_life_days=10.0, diffusion_rate=0.0)
    f2.inject(0, 8.0)
    f2.evolve(10.0, None)
    assert f2.total == pytest.approx(4.0, abs=0)


def test_heatfield_evolve_zero_dt_is_identity():
    """evolve(0) changes nothing, with or without a kernel."""
    f = HeatField(3, half_life_days=5.0, diffusion_rate=1.0)
    f.inject(1, 2.0)
    h0 = f.h.copy()
    W, _ = block_W([3], within=1.0, bridges=())
    f.evolve(0.0, HeatKernel(W))
    np.testing.assert_array_equal(f.h, h0)
    f.evolve(0.0, None)
    np.testing.assert_array_equal(f.h, h0)


def test_heatfield_negative_dt_raises():
    """Time cannot run backwards: evolve(dt < 0) raises ValueError."""
    f = HeatField(2)
    with pytest.raises(ValueError):
        f.evolve(-0.001, None)


def test_heatfield_negative_injection_raises():
    """Heat injections are nonnegative: inject(i, a < 0) raises ValueError."""
    f = HeatField(2)
    with pytest.raises(ValueError):
        f.inject(0, -1.0)


def test_heatfield_bad_constructor_params_raise():
    """half_life_days must be positive; diffusion_rate must be nonnegative."""
    with pytest.raises(ValueError):
        HeatField(3, half_life_days=0.0)
    with pytest.raises(ValueError):
        HeatField(3, half_life_days=-1.0)
    with pytest.raises(ValueError):
        HeatField(3, diffusion_rate=-0.5)


def test_heatfield_kernel_size_mismatch_raises():
    """evolve refuses a kernel whose n differs from the field's row count."""
    f = HeatField(3, diffusion_rate=1.0)
    f.inject(0, 1.0)
    W, _ = block_W([4], within=1.0, bridges=())
    with pytest.raises(ValueError):
        f.evolve(1.0, HeatKernel(W))


def test_heatfield_add_and_remove_nodes_keep_alignment():
    """add_node appends a cold row at the returned index; remove_nodes drops exactly
    the given positions, preserving the order and values of the survivors."""
    f = HeatField(3, diffusion_rate=0.0)
    for i, a in enumerate([1.0, 2.0, 3.0]):
        f.inject(i, a)
    idx = f.add_node()
    assert idx == 3
    assert f.h.size == 4 and f.h[3] == 0.0
    f.inject(3, 4.0)
    f.remove_nodes([0, 2])
    np.testing.assert_array_equal(f.h, [2.0, 4.0])
    f.remove_nodes([])  # no-op
    np.testing.assert_array_equal(f.h, [2.0, 4.0])


def test_heatfield_diffusion_conserves_then_decay_removes():
    """evolve = decay o diffusion: total after evolve(dt) equals
    total before * 2^{-dt/half_life} — diffusion itself removes nothing."""
    W, _ = block_W([4, 4], within=1.0, bridges=[(3, 4, 0.3)])
    kernel = HeatKernel(W)
    f = HeatField(8, half_life_days=20.0, diffusion_rate=2.0)
    f.inject(0, 5.0)
    f.inject(6, 1.0)
    total0 = f.total
    f.evolve(4.0, kernel)
    assert f.total == pytest.approx(total0 * 2.0 ** (-4.0 / 20.0), abs=1e-9)
    assert f.h.min() >= 0.0
    # heat actually moved (diffusion happened, not just decay)
    assert f.h[1] > 0.0


def test_heatfield_empty_field_evolve_is_safe():
    """A 0-node field evolves without error and stays empty."""
    f = HeatField(0)
    f.evolve(5.0, None)
    assert f.h.size == 0
    assert f.total == 0.0


# ---------------------------------------------------------------------------
# HeatKernel numerical edges
# ---------------------------------------------------------------------------

def test_kernel_empty_graph_n0():
    """n=0: kernel builds, propagates the empty vector, impulse is empty, gap 0."""
    k = HeatKernel(sp.csr_matrix((0, 0)))
    assert k.n == 0
    assert k.spectral_gap == 0.0
    out = k.propagate(np.zeros(0), 3.0)
    assert out.size == 0
    assert k.impulse([], 1.0).size == 0


def test_kernel_single_node_n1():
    """n=1 (necessarily isolated): heat sits still for any t; gap is 0."""
    k = HeatKernel(sp.csr_matrix((1, 1)))
    assert k.spectral_gap == 0.0
    rho0 = k.impulse(0, 2.0)
    for t in [0.01, 1.0, _T_LONG]:
        rho = k.propagate(rho0, t)
        assert_finite(rho)
        assert rho[0] == pytest.approx(2.0, abs=1e-12)


def test_kernel_two_node_bond_n2():
    """n=2 single bond: conserves mass, stays nonnegative, and equilibrates to
    the (equal-degree) 50/50 split."""
    W = sp.csr_matrix(np.array([[0.0, 0.7], [0.7, 0.0]]))
    k = HeatKernel(W)
    rho0 = np.array([1.0, 0.0])
    for t in [0.1, 1.0, 10.0]:
        rho = k.propagate(rho0, t)
        assert_finite(rho)
        assert abs(rho.sum() - 1.0) < 1e-9
        assert rho.min() >= -1e-12
    np.testing.assert_allclose(k.propagate(rho0, 1e4), [0.5, 0.5], atol=1e-9, rtol=0)
    # semigroup on the tiny graph too
    np.testing.assert_allclose(k.propagate(k.propagate(rho0, 0.4), 0.6),
                               k.propagate(rho0, 1.0), atol=1e-9, rtol=0)


def test_kernel_all_isolated_graph_is_identity():
    """W = 0 (every node isolated): propagate is the identity at every t; no NaN/Inf."""
    n = 5
    k = HeatKernel(sp.csr_matrix((n, n)))
    rho0 = rng_nonneg(n, seed=4)
    for t in [0.01, 1.0, 1e3, _T_LONG]:
        rho = k.propagate(rho0, t)
        assert_finite(rho)
        np.testing.assert_allclose(rho, rho0, atol=1e-12, rtol=0)


def test_kernel_duplicate_rows_are_symmetric_and_finite():
    """Two nodes with identical bond rows (duplicate embeddings) get identical heat
    by symmetry; the degenerate spectrum produces no NaN/Inf and conserves mass."""
    # nodes 0 and 1 are exact structural twins: bonded to each other and
    # identically to nodes 2 and 3.
    W = np.array([
        [0.0, 1.0, 0.6, 0.3],
        [1.0, 0.0, 0.6, 0.3],
        [0.6, 0.6, 0.0, 0.9],
        [0.3, 0.3, 0.9, 0.0],
    ])
    k = HeatKernel(sp.csr_matrix(W))
    rho0 = k.impulse(2, 1.0)  # symmetric source w.r.t. the twins
    for t in [0.1, 1.0, 10.0, 1e3]:
        rho = k.propagate(rho0, t)
        assert_finite(rho)
        assert abs(rho.sum() - 1.0) < 1e-9
        assert rho.min() >= -1e-12
        assert rho[0] == pytest.approx(rho[1], abs=1e-9)


def test_kernel_impulse_accumulates_repeated_indices():
    """impulse sums amounts over repeated indices and leaves other rows cold."""
    W, _ = block_W([4], within=1.0, bridges=())
    k = HeatKernel(W)
    rho = k.impulse([0, 0, 2], 0.5)
    np.testing.assert_array_equal(rho, [1.0, 0.0, 0.5, 0.0])
    np.testing.assert_array_equal(k.impulse(1), [0.0, 1.0, 0.0, 0.0])


def test_kernel_negative_t_returns_copy():
    """t <= 0 returns an unchanged copy (no backwards heat flow), not a view."""
    W, _ = block_W([3], within=1.0, bridges=())
    k = HeatKernel(W)
    rho0 = np.array([1.0, 2.0, 3.0])
    out = k.propagate(rho0, -1.0)
    np.testing.assert_array_equal(out, rho0)
    out[0] = 99.0
    assert rho0[0] == 1.0  # copy, not aliased


# ---------------------------------------------------------------------------
# membrane_heat / membrane_retention accounting
# ---------------------------------------------------------------------------

def test_membrane_heat_sums_per_label_and_clips_negatives():
    """membrane_heat partitions clipped heat mass by membrane label."""
    heat = np.array([1.0, -0.5, 2.0, 3.0, 0.0])
    labels = np.array([0, 0, 1, 1, 2])
    out = membrane_heat(heat, labels)
    assert out == {0: 1.0, 1: 5.0, 2: 0.0}
    assert sorted(out) == [0, 1, 2]


def test_membrane_retention_on_planted_graph_starts_high():
    """On the planted 3-membrane cosine graph, an impulse is mostly retained at
    small t and relaxes toward the membrane's degree share at large t."""
    W, labels = planted_W(seed=11)
    k = HeatKernel(W)
    r = membrane_retention(k, labels, source=0, t_grid=[0.0, 0.05, 1e4])
    assert r[0] == pytest.approx(1.0, abs=1e-12)
    assert r[1] > 0.8  # strong walls: heat mostly stays home early
    d = np.asarray(sp.csr_matrix(W).sum(axis=1)).ravel()
    share = d[labels == labels[0]].sum() / d.sum()
    assert r[2] == pytest.approx(share, abs=1e-6)


# ------------------------------------------------- disconnected spectra
# `HeatKernel.eigenvalues` routes through `smallest_eigpairs`, whose ARPACK path cannot resolve
# a null space of dimension > 1: a Krylov method started from ONE v0 recovers at most one
# direction per DISTINCT eigenvalue, so it fills the remaining slots with the next eigenvalues
# it finds. The heat Laplacian ZEROES an isolated node's row and column, so 0 carries
# multiplicity `connected_components(W)` and a mature bond graph -- which routinely has detached
# components, since `effective_W` drops decayed bonds -- hits this whenever n > dense_crossover.
# Every other test in this file runs at n <= 60, i.e. always the dense branch, so this path had
# no coverage at all. `smallest_eigpairs` now solves per component.

#: The shipped `smallest_eigpairs` default. Tests below must exceed it to reach the sparse path.
_DEFAULT_CROSSOVER = DENSE_CROSSOVER

#: Long-time horizon for the sweep tests. Chebyshev propagation STEP-SPLITS at `_CHEB_T_STEP`
#: (20 days), so cost is linear in t: t=1e6 is 50,000 identical applications of the same
#: three-term recurrence, where t=1e4 is 500. What these sweeps assert -- finiteness,
#: nonnegativity, conservation -- is a property of that recurrence and of error accumulating
#: across steps, and 500 steps already accumulates it; the next 49,500 re-run one code path with
#: no new branch. Capping here took the file from 22s to ~4s.
#: `test_propagate_survives_the_extreme_long_time_limit` keeps one uncapped case.
_T_LONG = 1e4


def _block_cliques(sizes):
    """Block-diagonal cliques: a graph with exactly len(sizes) connected components."""
    n = int(sum(sizes))
    W = np.zeros((n, n))
    off = 0
    for s in sizes:
        if s > 1:
            W[off:off + s, off:off + s] = np.ones((s, s)) - np.eye(s)
        off += s
    return sp.csr_matrix(W)


def _exact_bottom(kernel, count):
    L = kernel._L.toarray() if sp.issparse(kernel._L) else np.asarray(kernel._L)
    return np.sort(np.linalg.eigvalsh(0.5 * (L + L.T)))[:count]


@pytest.mark.parametrize("sizes,label", [
    ([60] * 40, "40 cliques of 60"),
    ([2100] + [100] * 1, "one big clique plus a small detached one"),
    ([2100] + [1] * 100, "one clique plus 100 isolated nodes"),
])
def test_heat_spectrum_is_exact_past_the_dense_crossover(sizes, label):
    """Before the per-component solve this returned a bottom-32 with max error ~1.0."""
    k = HeatKernel(_block_cliques(sizes))
    # MUST exceed the shipped dense_crossover, or this silently tests the dense branch and
    # would pass with the per-component solve removed -- the same blind spot that hid the bug.
    assert k.n > _DEFAULT_CROSSOVER, f"n={k.n} does not reach the sparse path"
    got = k.eigenvalues(32)
    assert np.abs(got - _exact_bottom(k, 32)).max() < 1e-10, label


def test_the_null_space_multiplicity_equals_the_component_count():
    """c components ⇒ exactly c zero eigenvalues. This is what a single-v0 Krylov solve misses."""
    sizes = [80] * 30                                   # n = 2400 > crossover, 30 components
    k = HeatKernel(_block_cliques(sizes))
    vals = k.eigenvalues(len(sizes) + 4)
    assert int(np.sum(vals < 1e-9)) == len(sizes)
    assert vals[len(sizes)] > 1e-3                      # and the next one is genuinely nonzero


def test_mixing_probe_timescale_is_not_off_by_three_orders():
    """The value `_consolidate` actually reads, through to `t_ref`.

    With a 40-component graph the true lambda_m for m=12 is 0, so `t_ref` must saturate at the
    500 cap. The unresolved null space returned ~1.03 instead, collapsing t_ref to 0.48 -- a
    ~1000x change in the diffusion time `membrane_retention` probes at, written per membrane per
    epoch into persisted state.
    """
    k = HeatKernel(_block_cliques([60] * 40))        # n = 2400, past the crossover
    m = 12
    lam_mix = float(k.eigenvalues(m + 1)[min(m, k.n - 1)])
    t_ref = min(0.5 / max(lam_mix, 1e-3), 500.0)
    assert lam_mix < 1e-9, f"lambda_m should be 0 with 40 components, got {lam_mix}"
    assert t_ref == pytest.approx(500.0)


def test_isolated_nodes_are_read_off_the_diagonal_for_either_laplacian():
    """A size-1 block's eigenvalue is its diagonal entry, which differs BY OPERATOR: heat zeroes
    an isolated row/col (0), while the spectral Laplacian keeps diag 1. Solving per component has
    to get both right without knowing which operator it was handed."""
    from cognition.ng_engine._kernel import laplacian
    from cognition.ng_engine._kernel.spectral import smallest_eigpairs
    W = _block_cliques([2100] + [1] * 100)           # n = 2200, past the crossover
    heat_vals = HeatKernel(W).eigenvalues(8)
    assert np.allclose(heat_vals, 0.0, atol=1e-10)       # heat: isolated ⇒ 0

    l_spec, _ = laplacian.normalized_sym(W)
    spec_vals, _ = smallest_eigpairs(l_spec, 8, dense_crossover=64)
    exact = np.sort(np.linalg.eigvalsh(l_spec.toarray()))[:8]
    assert np.abs(spec_vals - exact).max() < 1e-10       # spectral: isolated ⇒ 1


def test_per_component_solve_is_a_no_op_on_a_connected_graph():
    n = 2200                                             # past the crossover: sparse path
    A = np.zeros((n, n))
    for i in range(n - 1):                               # a path: connected by construction
        A[i, i + 1] = A[i + 1, i] = 1.0
    k = HeatKernel(sp.csr_matrix(A))
    assert k.n > _DEFAULT_CROSSOVER
    got = k.eigenvalues(16)
    assert np.abs(got - _exact_bottom(k, 16)).max() < 1e-9


def test_evolve_skips_diffusion_once_the_decay_factor_has_underflowed():
    """Chebyshev cost is O(t * nnz), so a huge dt buys real work that is then multiplied by
    exactly 0. Guarded; the result is unchanged (all zero) either way."""
    n = 400
    A = np.zeros((n, n))
    for i in range(n - 1):
        A[i, i + 1] = A[i + 1, i] = 1.0
    k = HeatKernel(sp.csr_matrix(A))
    f = HeatField(n, half_life_days=30.0, diffusion_rate=1.0)
    f.h[:] = 1.0
    f.evolve(1e5, k)                                     # 2^(-1e5/30) underflows to 0.0
    assert f.h.sum() == 0.0


def test_propagate_survives_the_extreme_long_time_limit():
    """The one uncapped horizon in this file. `_T_LONG` covers the recurrence and its error
    accumulation; this covers the extreme itself, so the cap above cannot quietly hide a blow-up
    that only appears four orders out."""
    W, _ = planted_W(seed=23)
    k = HeatKernel(W)
    rho0 = np.random.default_rng(0).uniform(0.0, 1.0, size=k.n)
    rho = k.propagate(rho0, 1e6)
    assert_finite(rho)
    assert rho.min() >= -1e-12
    assert rho.sum() == pytest.approx(rho0.sum(), rel=1e-6)


def _interleaved_blocks(sizes, seed=0):
    """Block-diagonal in structure but PERMUTED in index order, so `connected_components`
    labels are not contiguous runs of rows. `_block_cliques` cannot produce this shape, and it
    is the shape a grouping refactor would silently get wrong."""
    rng = np.random.default_rng(seed)
    n = int(sum(sizes))
    perm = rng.permutation(n)
    A = np.zeros((n, n))
    off = 0
    for s in sizes:
        ids = perm[off:off + s]
        for a in range(s - 1):                           # a path within the block
            i, j = int(ids[a]), int(ids[a + 1])
            A[i, j] = A[j, i] = 0.8
        off += s
    return sp.csr_matrix(A)


def test_component_grouping_is_ascending_by_label_and_by_row():
    """`_eigpairs_by_component` pools candidates and breaks ties with a STABLE sort, so its
    determinism rests on blocks arriving in ascending label order with ascending rows inside
    each. Pinned on interleaved labels, where index order and label order disagree."""
    from cognition.ng_engine._kernel.spectral import _components, _group_by_label

    W = _interleaved_blocks([700, 600, 500, 400, 200] + [1] * 20, seed=5)
    labels = _components(HeatKernel(W)._L)
    assert labels is not None
    groups = _group_by_label(labels)

    assert len(groups) == int(labels.max()) + 1          # every label present, none merged
    assert [int(labels[g[0]]) for g in groups] == list(range(len(groups)))   # ascending label
    for g in groups:
        assert np.all(np.diff(g) > 0)                    # ascending rows within a block
        assert len(set(labels[g].tolist())) == 1         # one label per block
    assert sorted(np.concatenate(groups).tolist()) == list(range(W.shape[0]))  # a partition


def test_components_ignores_the_diagonal():
    """`_components` does not strip the diagonal, because a self-edge cannot join two
    components. Pinned rather than trusted: the diagonal of a normalized Laplacian is nonzero
    on every non-isolated row, so a grouping that counted it would still have to agree with one
    that explicitly removed it."""
    from cognition.ng_engine._kernel.spectral import _components

    W = _interleaved_blocks([600] * 4 + [1] * 3, seed=9)
    L = HeatKernel(W)._L
    assert (L.diagonal() != 0).any(), "fixture must have a nonzero diagonal to be meaningful"

    stripped = sp.lil_matrix(sp.csr_matrix(L) != 0)      # the explicit strip, for comparison
    stripped.setdiag(False)
    n_ref, ref = sp.csgraph.connected_components(stripped.tocsr(), directed=False)

    got = _components(L)
    assert got is not None
    assert int(got.max()) + 1 == n_ref == 7
    assert np.array_equal(got, ref)


def test_components_splits_on_a_stored_zero():
    """`_components` compares VALUES (`!= 0`), and that is load-bearing, not decorative.

    `connected_components` walks the STRUCTURE, so a stored 0.0 reads as an edge to it and would
    fuse the two components it sits between. `heat` does not currently produce one -- scipy prunes
    them out of `keep @ L @ keep`, leaving isolated rows structurally empty -- so without this
    test the guarantee is unexercised and a refactor to the bare structural pattern passes.
    """
    from cognition.ng_engine._kernel.spectral import _components

    # Two singletons joined ONLY by an explicitly stored 0.0 (hand-built: the constructor
    # prunes a zero passed as data, so indptr/indices must be given directly).
    m = sp.csr_matrix((np.array([0.0, 0.0]), np.array([1, 0]), np.array([0, 1, 2])), shape=(2, 2))
    assert m.nnz == 2 and np.all(m.data == 0.0), "fixture must actually store the zeros"
    assert sp.csgraph.connected_components(m, directed=False)[0] == 1   # structure: one component

    labels = _components(m)
    assert labels is not None, "a stored zero is not an edge: these are two components"
    assert int(labels.max()) + 1 == 2
