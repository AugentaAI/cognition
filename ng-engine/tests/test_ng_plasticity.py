"""Tests for cognition/ng_engine/plasticity.py — bonds with bounded Hebbian plasticity.

Pins down the stability disciplines the module docstring promises:
  - homeostatic cap (no Hebbian runaway),
  - min-endpoint reinforcement floor (one-sided flames must not consolidate),
  - exact exponential decay (never resurrects),
  - graveyard semantics (neglect-broken pairs need evidence/force to re-wire),
  - effective_W as a valid heat-kernel input (symmetric, nonnegative, PSD Laplacian),
  - determinism of the bond table under identical op sequences.

All timestamps are explicit tz-aware datetimes; no wall clock, no randomness
without a fixed seed.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine.plasticity import Bond, BondGraph, _key


T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def _t(days: float = 0.0) -> datetime:
    """Deterministic timestamp offset from the fixed epoch T0."""
    return T0 + timedelta(days=days)


def _graph_ab(semantic: float = 0.8) -> BondGraph:
    g = BondGraph()
    g.add("a", "b", semantic, _t())
    return g


# --------------------------------------------------------------------------- cap
def test_homeostatic_cap_no_runaway():
    """φ ← min(φ_max, φ + η·h_a·h_b): 1000 rounds of enormous co-heat never push
    φ past φ_max — the hot→stronger→hotter loop saturates instead of running away."""
    g = _graph_ab()
    phi_max = 2.5
    heats = {"a": 1e6, "b": 1e6}          # co-heat 1e12 per round
    for r in range(1000):
        g.reinforce(heats, eta=0.7, phi_max=phi_max, t=_t(r * 1e-3))
    b = g.bonds[_key("a", "b")]
    assert b.phi <= phi_max + 1e-12
    assert b.reinforcements == 1000
    assert b.last_reinforced_t == _t(999 * 1e-3)


def test_reinforce_moderate_heat_is_additive_below_cap():
    """Below the cap, reinforcement is exactly φ + η·h_a·h_b (auditable arithmetic)."""
    g = _graph_ab()
    g.reinforce({"a": 0.4, "b": 0.5}, eta=0.1, phi_max=10.0, t=_t())
    b = g.bonds[_key("a", "b")]
    assert b.phi == pytest.approx(1.0 + 0.1 * 0.4 * 0.5, rel=0, abs=1e-15)


def test_reinforce_rejects_nonpositive_phi_max():
    """φ_max ≤ 0 is a broken homeostat and must raise, not silently zero bonds."""
    g = _graph_ab()
    with pytest.raises(ValueError):
        g.reinforce({"a": 1.0, "b": 1.0}, eta=0.1, phi_max=0.0, t=_t())


# --------------------------------------------------------------------------- floor
def test_min_endpoint_floor_one_sided_flame_not_reinforced():
    """Product-floor regression: heats (1.2, 0.05) with floor 0.1 must NOT reinforce —
    the floor is on min(h_a, h_b), so a one-sided flame (product 0.06 > 0.1·0.1 or any
    product criterion) cannot keep a cross bond alive."""
    g = _graph_ab()
    n = g.reinforce({"a": 1.2, "b": 0.05}, eta=1.0, phi_max=5.0, t=_t(), floor=0.1)
    b = g.bonds[_key("a", "b")]
    assert n == 0
    assert b.phi == 1.0
    assert b.reinforcements == 0
    assert b.last_reinforced_t is None


def test_min_endpoint_floor_co_reliving_is_reinforced():
    """Symmetric co-heat (0.3, 0.3) clears the same floor 0.1 and DOES consolidate."""
    g = _graph_ab()
    n = g.reinforce({"a": 0.3, "b": 0.3}, eta=1.0, phi_max=5.0, t=_t(), floor=0.1)
    b = g.bonds[_key("a", "b")]
    assert n == 1
    assert b.phi == pytest.approx(1.0 + 0.3 * 0.3, rel=0, abs=1e-15)
    assert b.reinforcements == 1
    assert b.last_reinforced_t == _t()


def test_reinforce_missing_heat_treated_as_cold():
    """Endpoints absent from heat_by_id count as 0 heat: no reinforcement."""
    g = _graph_ab()
    assert g.reinforce({"a": 5.0}, eta=1.0, phi_max=5.0, t=_t(), floor=0.1) == 0
    assert g.bonds[_key("a", "b")].phi == 1.0


# --------------------------------------------------------------------------- decay
def test_decay_exact_exponential():
    """decay(dt, hl) multiplies φ by exactly 2^{−dt/hl} (φ born at 1.0 → φ == factor)."""
    g = _graph_ab()
    g.decay(dt_days=3.0, half_life_days=6.0)
    assert g.bonds[_key("a", "b")].phi == 2.0 ** (-3.0 / 6.0)


def test_decay_half_life_halves():
    """dt equal to one half-life exactly halves φ."""
    g = _graph_ab()
    g.decay(dt_days=7.0, half_life_days=7.0)
    assert g.bonds[_key("a", "b")].phi == pytest.approx(0.5, rel=0, abs=1e-15)


def test_decay_monotone_and_never_resurrects():
    """Repeated positive-dt decay is strictly decreasing and never increases φ
    (decay can only weaken; it can never resurrect strength)."""
    g = _graph_ab()
    prev = g.bonds[_key("a", "b")].phi
    for _ in range(50):
        g.decay(dt_days=1.0, half_life_days=5.0)
        cur = g.bonds[_key("a", "b")].phi
        assert cur < prev
        assert cur > 0.0
        prev = cur


def test_decay_dt_zero_is_noop():
    """dt=0 leaves every φ bit-identical."""
    g = _graph_ab()
    g.reinforce({"a": 0.5, "b": 0.5}, eta=0.3, phi_max=3.0, t=_t())
    before = g.bonds[_key("a", "b")].phi
    g.decay(dt_days=0.0, half_life_days=5.0)
    assert g.bonds[_key("a", "b")].phi == before


def test_decay_negative_dt_raises():
    """Time cannot run backwards: negative dt must raise, not amplify φ."""
    g = _graph_ab()
    with pytest.raises(ValueError):
        g.decay(dt_days=-1.0, half_life_days=5.0)


def test_decay_does_not_resurrect_pruned_bond():
    """A bond broken by prune stays gone through subsequent decay calls."""
    g = _graph_ab()
    g.decay(dt_days=100.0, half_life_days=1.0)
    broken = g.prune(phi_break=0.05)
    assert len(broken) == 1
    g.decay(dt_days=1.0, half_life_days=1.0)
    assert len(g) == 0
    assert _key("a", "b") in g.graveyard


# --------------------------------------------------------------------------- graveyard
def test_prune_moves_pair_to_graveyard_and_returns_records():
    """prune() removes weak bonds, registers the pair in the graveyard, and returns
    the broken Bond records (the forgetting profile's evidence)."""
    g = BondGraph()
    g.add("a", "b", 0.9, _t())
    g.add("a", "c", 0.9, _t())
    g.bonds[_key("a", "b")].phi = 0.01       # decayed below threshold
    broken = g.prune(phi_break=0.05)
    assert [type(b) for b in broken] == [Bond]
    assert {(b.a_id, b.b_id) for b in broken} == {_key("a", "b")}
    assert _key("a", "b") in g.graveyard
    assert _key("a", "b") not in g.bonds
    assert _key("a", "c") in g.bonds          # survivor untouched


def test_graveyard_refuses_routine_readd():
    """A neglect-broken pair cannot re-form via routine add(): returns None, bond table
    unchanged — forgetting is structurally possible."""
    g = _graph_ab()
    g.bonds[_key("a", "b")].phi = 0.0
    g.prune(phi_break=0.1)
    assert g.add("a", "b", 0.99, _t(1)) is None
    assert g.add("b", "a", 0.99, _t(1)) is None   # canonical key: order-insensitive refusal
    assert len(g) == 0
    assert _key("a", "b") in g.graveyard


def test_graveyard_force_resurrects_and_clears():
    """add(force=True) is the evidence path: it re-wires the pair, removes it from the
    graveyard, and starts a fresh record (φ back to 1.0, new born_t)."""
    g = _graph_ab()
    g.bonds[_key("a", "b")].phi = 0.0
    g.prune(phi_break=0.1)
    b = g.add("a", "b", 0.7, _t(2), force=True)
    assert b is not None
    assert _key("a", "b") not in g.graveyard
    assert b.phi == 1.0
    assert b.semantic == 0.7
    assert b.born_t == _t(2)
    assert b.reinforcements == 0
    # once resurrected, routine adds work again
    assert g.add("a", "b", 0.5, _t(3)) is b


def test_drop_nodes_does_not_graveyard():
    """Detachment (drop_nodes) removes bonds but does NOT register the pairs in the
    graveyard — detachment is not neglect, so re-admission may re-bond freely."""
    g = BondGraph()
    g.add("a", "b", 0.9, _t())
    g.add("b", "c", 0.8, _t())
    g.add("c", "d", 0.7, _t())
    removed = g.drop_nodes(["b"])
    assert {(b.a_id, b.b_id) for b in removed} == {_key("a", "b"), _key("b", "c")}
    assert all(isinstance(b, Bond) for b in removed)
    assert len(g.graveyard) == 0
    assert list(g.bonds) == [_key("c", "d")]
    # pairs removed by detachment re-add without force
    assert g.add("a", "b", 0.9, _t(1)) is not None


# --------------------------------------------------------------------------- add()
def test_add_self_bond_raises():
    """An exp-node cannot bond with itself (zero diagonal is a structural invariant)."""
    g = BondGraph()
    with pytest.raises(ValueError):
        g.add("a", "a", 0.5, _t())


@pytest.mark.parametrize("bad", [0.0, -0.3, float("nan"), float("inf"), -float("inf")])
def test_add_nonpositive_or_nonfinite_semantic_raises(bad):
    """semantic must be a positive finite affinity; 0, negatives, NaN, ±inf all raise."""
    g = BondGraph()
    with pytest.raises(ValueError):
        g.add("a", "b", bad, _t())


def test_readd_existing_keeps_phi_takes_max_semantic():
    """Re-adding an existing pair refreshes semantics to the MAX of old/new and keeps
    the accumulated plasticity — consolidation survives topology refreshes."""
    g = _graph_ab(semantic=0.6)
    g.reinforce({"a": 1.0, "b": 1.0}, eta=0.5, phi_max=5.0, t=_t())
    phi_before = g.bonds[_key("a", "b")].phi
    assert phi_before == 1.5

    b = g.add("a", "b", 0.4, _t(1))           # weaker refresh: semantic unchanged
    assert b is g.bonds[_key("a", "b")]
    assert b.semantic == 0.6
    assert b.phi == phi_before

    b = g.add("b", "a", 0.9, _t(2))           # stronger refresh: semantic upgraded
    assert b.semantic == 0.9
    assert b.phi == phi_before
    assert b.reinforcements == 1              # history preserved, not reset
    assert len(g) == 1


def test_key_is_canonical_lexicographic():
    """Bonds are undirected: add(x, y) and add(y, x) address the same record."""
    g = BondGraph()
    b1 = g.add("zeta", "alpha", 0.5, _t())
    b2 = g.add("alpha", "zeta", 0.5, _t(1))
    assert b1 is b2
    assert (b1.a_id, b1.b_id) == ("alpha", "zeta")


# --------------------------------------------------------------------------- effective_W
def _demo_graph():
    """Four active nodes plus one cold-storage node, mixed reinforcement history."""
    g = BondGraph()
    g.add("a", "b", 0.9, _t())
    g.add("b", "c", 0.6, _t())
    g.add("c", "d", 0.4, _t())
    g.add("a", "d", 0.5, _t())
    g.add("d", "x", 0.8, _t())                # x will be left out of the active ids
    g.reinforce({"a": 0.5, "b": 0.5}, eta=1.0, phi_max=2.0, t=_t(1))
    g.decay(dt_days=2.0, half_life_days=10.0)
    return g


def test_effective_w_symmetric_nonnegative_zero_diagonal():
    """W_eff must be a valid heat-kernel input: symmetric, entrywise nonnegative,
    zero diagonal, entries equal to semantic × φ."""
    g = _demo_graph()
    ids = ["a", "b", "c", "d"]
    W = g.effective_W(ids)
    A = W.toarray()
    assert A.shape == (4, 4)
    assert np.array_equal(A, A.T)
    assert np.all(A >= 0)
    assert np.all(np.diag(A) == 0)
    b = g.bonds[_key("a", "b")]
    assert A[0, 1] == pytest.approx(b.semantic * b.phi, rel=0, abs=1e-15)


def test_effective_w_ignores_inactive_ids():
    """Bonds touching ids outside the active list are cold storage: they contribute
    nothing to W_eff, and W_eff's support is exactly the active-active bonds."""
    g = _demo_graph()
    ids = ["a", "b", "c", "d"]
    A = g.effective_W(ids).toarray()
    assert "x" not in ids and A.shape == (4, 4)   # x never gets a row
    # d—x bond must not leak anywhere
    expected_support = {(0, 1), (1, 2), (2, 3), (0, 3)}
    support = {tuple(sorted(p)) for p in zip(*np.nonzero(A))}
    assert support == expected_support


def test_effective_w_laplacian_psd():
    """L = D − W_eff is positive semidefinite (min eigenvalue ≥ −1e-9): the heat
    equation on this graph dissipates rather than explodes."""
    g = _demo_graph()
    ids = ["a", "b", "c", "d"]
    A = g.effective_W(ids).toarray()
    L = np.diag(A.sum(axis=1)) - A
    evals = np.linalg.eigvalsh(L)
    assert evals.min() >= -1e-9


def test_effective_w_empty_ids_and_no_bonds():
    """Degenerate inputs stay well-formed: empty id list → 0×0; unknown ids → all-zero."""
    g = _demo_graph()
    assert g.effective_W([]).shape == (0, 0)
    A = g.effective_W(["p", "q"]).toarray()
    assert A.shape == (2, 2) and np.all(A == 0)


# --------------------------------------------------------------------------- views
def test_from_semantic_builds_upper_triangle_bonds():
    """from_semantic reads a symmetric affinity matrix once per undirected pair,
    skipping the diagonal and zero entries."""
    ids = ["n0", "n1", "n2"]
    A = np.array([[0.0, 0.7, 0.0],
                  [0.7, 0.0, 0.2],
                  [0.0, 0.2, 0.0]])
    g = BondGraph.from_semantic(sp.csr_matrix(A), ids, _t())
    assert len(g) == 2
    assert g.bonds[_key("n0", "n1")].semantic == 0.7
    assert g.bonds[_key("n1", "n2")].semantic == pytest.approx(0.2)
    assert all(b.phi == 1.0 and b.born_t == _t() for b in g.bonds.values())


def test_isolated_and_degree():
    """isolated() lists exactly the active ids with zero surviving bonds."""
    g = BondGraph()
    g.add("a", "b", 0.9, _t())
    g.add("b", "c", 0.8, _t())
    assert g.isolated(["a", "b", "c", "d"]) == ["d"]
    assert g.degree_ids() == {"a": 1, "b": 2, "c": 1}
    g.drop_nodes(["b"])
    assert sorted(g.isolated(["a", "b", "c", "d"])) == ["a", "b", "c", "d"]


# --------------------------------------------------------------------------- determinism
def _run_sequence() -> BondGraph:
    """A fixed mixed op sequence (build → reinforce → decay → prune → force re-add)."""
    rng = np.random.default_rng(42)
    n = 8
    ids = [f"e{i}" for i in range(n)]
    M = rng.random((n, n))
    A = np.triu((M + M.T) / 2.0, k=1)
    A[A < 0.55] = 0.0                          # sparsify deterministically
    g = BondGraph.from_semantic(sp.csr_matrix(A + A.T), ids, _t())
    heats = {ids[i]: float(0.1 + 0.1 * i) for i in range(n)}
    g.reinforce(heats, eta=0.4, phi_max=2.0, t=_t(1), floor=0.15)
    g.decay(dt_days=4.0, half_life_days=3.0)
    g.reinforce({k: v * 0.5 for k, v in heats.items()}, eta=0.4, phi_max=2.0,
                t=_t(5), floor=0.15)
    g.prune(phi_break=0.5)
    g.drop_nodes(["e0"])
    for k in sorted(g.graveyard)[:1]:
        g.add(k[0], k[1], 0.6, _t(6), force=True)
    return g


def test_determinism_identical_op_sequences_identical_tables():
    """The bond table is a pure function of the op sequence: two independent runs of
    the same ops produce equal profiles, graveyards, and lengths."""
    g1, g2 = _run_sequence(), _run_sequence()
    assert len(g1) == len(g2) > 0
    assert g1.graveyard == g2.graveyard
    assert g1.profiles() == g2.profiles()


# --------------------------------------------------------------------------- profiles
def test_profiles_sorted_and_describe():
    """profiles() is sorted by canonical key; describe() is non-empty and names both
    endpoint ids (the 'why are these bonded?' one-lookup answer)."""
    g = BondGraph()
    g.add("gamma", "beta", 0.8, _t())
    g.add("alpha", "delta", 0.6, _t())
    g.reinforce({"beta": 0.4, "gamma": 0.4}, eta=1.0, phi_max=3.0, t=_t(1))
    profs = g.profiles()
    keys = [(p.a_id, p.b_id) for p in profs]
    assert keys == sorted(keys)
    for p in profs:
        text = p.describe()
        assert text
        assert p.a_id in text and p.b_id in text
    reinforced = next(p for p in profs if (p.a_id, p.b_id) == ("beta", "gamma"))
    assert reinforced.reinforcements == 1
    assert "reinforced 1×" in reinforced.describe()
    virgin = next(p for p in profs if (p.a_id, p.b_id) == ("alpha", "delta"))
    assert "never reinforced" in virgin.describe()


# --------------------------------------------------------------------------- deferred decay
# `decay_deferred` banks days instead of writing phi, and `effective_W` charges each bond the
# decay it owes from an array mirror rather than re-reading the Bond objects. Both are pure
# performance changes and both are easy to get subtly wrong, so these pin the equivalence.

def _pair_graph(n=6, semantic=0.8):
    """A path graph, all bonds born at T0."""
    g = BondGraph()
    ids = [f"n{i}" for i in range(n)]
    for i in range(n - 1):
        g.add(ids[i], ids[i + 1], semantic, T0)
    return g, ids


def test_deferred_decay_matches_eager_decay():
    """Banking days then settling equals decaying step by step, to float64 rounding."""
    eager, ids = _pair_graph()
    lazy, _ = _pair_graph()
    for _ in range(20):
        eager.decay(0.7, 5.0)
        lazy.decay_deferred(0.7, 5.0)
    lazy.settle()
    for k in eager.bonds:
        assert lazy.bonds[k].phi == pytest.approx(eager.bonds[k].phi, rel=1e-12)


def test_deferred_decay_visible_in_effective_w_before_settling():
    """The kernel must see banked decay even though phi has not been written yet."""
    g, ids = _pair_graph()
    before = g.effective_W(ids).toarray()
    g.decay_deferred(10.0, 10.0)                    # exactly one half-life
    after = g.effective_W(ids).toarray()
    assert np.allclose(after, 0.5 * before, rtol=1e-12)
    # ...and phi itself is still untouched, which is the whole point of deferring.
    assert all(b.phi == 1.0 for b in g.bonds.values())
    g.settle()
    assert all(b.phi == pytest.approx(0.5, rel=1e-12) for b in g.bonds.values())


def test_bond_born_after_decay_owes_nothing_for_it():
    """REGRESSION: deferred decay is per-bond, not one graph-wide scalar.

    A single pending-days scalar charged bonds for decay that elapsed before they existed,
    which moved phi by a median 2.5e-3 and changed which engrams formed.
    """
    g = BondGraph()
    g.add("a", "b", 0.8, T0)
    g.decay_deferred(10.0, 10.0)                    # one half-life passes
    g.add("c", "d", 0.8, T0 + timedelta(days=10))   # born AFTER it
    ids = ["a", "b", "c", "d"]
    W = g.effective_W(ids).toarray()
    assert W[0, 1] == pytest.approx(0.8 * 0.5, rel=1e-12)   # old bond: charged
    assert W[2, 3] == pytest.approx(0.8 * 1.0, rel=1e-12)   # new bond: untouched
    g.settle()
    assert g.bonds[_key("a", "b")].phi == pytest.approx(0.5, rel=1e-12)
    assert g.bonds[_key("c", "d")].phi == pytest.approx(1.0, rel=1e-12)


def _weff_from_bonds(g, ids):
    """effective_W computed by reading the Bond objects — the mirror's reference."""
    pos = {nid: p for p, nid in enumerate(ids)}
    n = len(ids)
    hl, clock = g._half_life_days, g._decay_clock
    rows, cols, vals = [], [], []
    for b in g.bonds.values():
        i, j = pos.get(b.a_id), pos.get(b.b_id)
        if i is None or j is None:
            continue
        f = 1.0
        if hl and hl > 0 and clock > b.decay_clock:
            f = float(np.exp2(-(clock - b.decay_clock) / hl))
        w = b.semantic * b.phi * b.telemetry * f
        if w > 0:
            rows += [i, j]
            cols += [j, i]
            vals += [w, w]
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def test_effective_w_array_mirror_matches_direct_read_through_every_mutation():
    """The mirror is incremental, so every path that changes a bond must keep it honest."""
    g, ids = _pair_graph(n=8)
    ids = ids + ["never_bonded"]

    def check(label):
        got, exp = g.effective_W(ids).toarray(), _weff_from_bonds(g, ids).toarray()
        assert np.array_equal(got, exp), f"mirror diverged after {label}"

    check("construction")
    g.add("n0", "n4", 0.9, T0)                        # brand-new pair -> appended row
    check("add(new)")
    g.add("n0", "n1", 0.95, T0)                       # refresh -> semantic updated in place
    check("add(refresh)")
    g.decay_deferred(3.0, 6.0)
    check("decay_deferred")
    g.reinforce({i: 1.0 for i in ids}, eta=0.2, phi_max=2.0, t=T0 + timedelta(days=3))
    check("reinforce")
    g.set_telemetry(g.bonds[_key("n2", "n3")], 0.25)   # the one field written from outside
    check("set_telemetry")
    g.decay_deferred(60.0, 6.0)                        # drive most bonds under the threshold
    broken = g.prune(0.5)
    assert broken, "expected the prune path to fire so the rebuild is exercised"
    check("prune")
    g.drop_nodes(["n5"])
    check("drop_nodes")


def test_effective_w_mirror_catches_prune_then_add_restoring_the_count():
    """REGRESSION: a removal followed by an addition puts the bond COUNT back where it was
    while the mirror still holds the removed row and lacks the added one. There must be NO
    `effective_W` call between the two -- one would rebuild the mirror and hide the race, which
    is exactly how an earlier version of this test passed against a count-only validity check.
    """
    g = BondGraph()
    ids = ["n0", "n1", "n2", "n3", "n4", "n5"]
    g.add("n0", "n1", 0.8, T0, phi=1.0)
    g.add("n1", "n2", 0.8, T0, phi=0.9)
    g.add("n2", "n3", 0.8, T0, phi=0.4)                 # the only one under the threshold
    g.effective_W(ids)                                  # mirror valid, rows == len(bonds)
    m_before = g._m

    assert len(g.prune(0.5)) == 1, "the race needs EXACTLY one removal"
    g.add("n4", "n5", 0.7, T0)                          # ...and exactly one addition
    assert len(g.bonds) == m_before == g._m, "the race this test exists for did not occur"

    W = g.effective_W(ids).toarray()
    assert np.array_equal(W, _weff_from_bonds(g, ids).toarray())
    assert W[2, 3] == 0.0, "the pruned bond is still in the matrix"
    assert W[4, 5] > 0.0, "the added bond is missing from the matrix"


def test_effective_w_mirror_survives_direct_dict_assignment():
    """`persistence` restores a snapshot by writing into `.bonds` directly, bypassing `add`."""
    g, ids = _pair_graph(n=4)
    g.effective_W(ids)                                  # populate the mirror
    b = Bond(a_id="n0", b_id="n3", semantic=0.6, phi=1.0, born_t=T0)
    g.bonds[_key("n0", "n3")] = b                       # no add(), no set_telemetry()
    assert np.array_equal(g.effective_W(ids).toarray(), _weff_from_bonds(g, ids).toarray())


def test_settle_rebuilds_rather_than_crashing_on_an_out_of_band_key_swap():
    """A bare `del` plus a bare insert of a DIFFERENT key leaves `len(bonds)` unchanged, so the
    O(1) `_rows_valid` check cannot see it and `_row_of` names a key that is gone. Nothing in the
    package does this, but `_settle` is reached from public methods, so it rebuilds instead of
    raising KeyError."""
    g, ids = _pair_graph(n=5)
    g.effective_W(ids)                                   # populate the mirror
    g.decay_deferred(3.0, 6.0)
    victim = _key("n0", "n1")
    assert victim in g.bonds
    del g.bonds[victim]                                  # out of band, no flag, no mirror update
    g.bonds[_key("n0", "n4")] = Bond(a_id="n0", b_id="n4", semantic=0.5, phi=1.0, born_t=T0)
    assert len(g.bonds) == g._m, "the test needs the count to still match"

    g.settle()                                           # must not raise
    assert np.array_equal(g.effective_W(ids).toarray(), _weff_from_bonds(g, ids).toarray())
    assert victim not in g._row_of


# ------------------------------------------------------------- vectorized reinforce
def _reinforce_reference(g: BondGraph, heat_by_id, eta, phi_max, t, floor=1e-9) -> int:
    """The per-bond loop `reinforce` replaced, kept verbatim as the parity oracle."""
    floor = max(float(floor), 1e-9)
    g._settle()
    count = 0
    mirror = g._phi if g._rows_valid() else None
    for k, b in g.bonds.items():
        ha = heat_by_id.get(b.a_id, 0.0)
        hb = heat_by_id.get(b.b_id, 0.0)
        if not (np.isfinite(ha) and np.isfinite(hb)):
            continue
        if min(ha, hb) >= floor:
            b.phi = min(phi_max, b.phi + eta * ha * hb)
            b.last_reinforced_t = t
            b.reinforcements += 1
            if mirror is not None:
                mirror[g._row_of[k]] = b.phi
            count += 1
    return count


def _random_graph(seed: int, n: int = 60, m: int = 400):
    rng = np.random.default_rng(seed)
    ids = [f"n{i:03d}" for i in range(n)]
    g = BondGraph()
    for _ in range(m):
        a, b = rng.choice(n, 2, replace=False)
        g.add(ids[a], ids[b], float(rng.uniform(0.05, 1.0)), _t(),
              phi=float(rng.uniform(0.2, 2.5)))
    return g, ids, rng


@pytest.mark.parametrize("seed", range(6))
def test_vectorized_reinforce_equals_the_per_bond_loop(seed):
    """Same bonds reinforced, same phi to the bit, same counters and timestamps, across several
    recalls with deferred decay between them, heats under the floor, NaN/inf heats, ids outside
    the graph, endpoints the caller does not name, and phi hitting the cap (int and float)."""
    import copy
    g, ids, rng = _random_graph(seed)
    ref = copy.deepcopy(g)
    for r in range(5):
        heats = {}
        for nid in ids:
            u = rng.uniform()
            if u < 0.15:
                continue                                   # not named: cold
            heats[nid] = (float(rng.uniform(0.0, 1.5)) if u > 0.2
                          else float(rng.choice([np.nan, np.inf, 0.05])))
        heats["ghost"] = 0.9                               # an id with no bond
        dt = float(rng.uniform(0.0, 3.0))
        for gg in (g, ref):
            gg.decay_deferred(dt, 20.0)
        kw = dict(eta=0.7, phi_max=3.0 if r % 2 else 2, t=_t(r + 1), floor=0.1 if r % 3 else 0.0)
        n_new = g.reinforce(heats, **kw)
        n_ref = _reinforce_reference(ref, heats, **kw)
        assert n_new == n_ref
        assert list(g.bonds) == list(ref.bonds)
        for k in ref.bonds:
            a, b = g.bonds[k], ref.bonds[k]
            assert (a.phi, type(a.phi), a.reinforcements, a.last_reinforced_t, a.decay_clock) == \
                   (b.phi, type(b.phi), b.reinforcements, b.last_reinforced_t, b.decay_clock)
        assert np.array_equal(g.effective_W(ids).toarray(), ref.effective_W(ids).toarray())


def test_vectorized_reinforce_after_out_of_band_restore():
    """A graph restored by writing `.bonds` directly (persistence) has an invalid mirror; the
    vectorized path rebuilds it rather than reading stale rows."""
    g = BondGraph()
    for a, b in (("a", "b"), ("b", "c"), ("c", "d")):
        g.bonds[_key(a, b)] = Bond(a_id=a, b_id=b, semantic=0.5, phi=1.0, born_t=T0)
    n = g.reinforce({"a": 0.5, "b": 0.5, "c": 0.05}, eta=1.0, phi_max=4.0, t=_t(), floor=0.1)
    assert n == 1
    assert g.bonds[("a", "b")].phi == 1.0 + 0.25 and g.bonds[("b", "c")].phi == 1.0
