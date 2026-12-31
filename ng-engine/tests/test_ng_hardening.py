"""NG — hostile-input hardening regression tests.

Every case here is an out-of-operating-domain input (NaN / Inf / extreme magnitude / malformed
param) that the modules were silently mishandling before the hardening pass. Real inputs are
unit-norm embeddings with cosine bonds in [-1, 1]; these prove the boundary now FAILS LOUDLY
(or clamps) instead of corrupting the engram space.

The shared root cause: `x < 0` guards are bypassed by NaN (`NaN < 0` is False), plus a few
overflow / self-dot>1 spots. Guards were rewritten as `not (x >= 0)` / explicit np.isfinite.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine.contract import ExpNode
from cognition.ng_engine.engram import EngramLedger, _id_num
from cognition.ng_engine.forgetting import sweep
from cognition.ng_engine.heat import HeatField, HeatKernel
from cognition.ng_engine.novelty import assess
from cognition.ng_engine.plasticity import BondGraph

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


# --------------------------------------------------------------------- contract.py
def test_expnode_extreme_magnitude_does_not_silently_zero():
    """A component ~1e154 overflows the raw norm to +inf → a silent all-zero unit vector.
    Pre-scaling by max|v| must instead yield a genuine unit vector."""
    v = np.array([1e154, 1e154, 0.0, 0.0])
    node = ExpNode(node_id="big", text="x", timestamp=T0, embedding=v)
    assert np.isclose(np.linalg.norm(node.embedding), 1.0)
    assert node.embedding.any()                     # NOT the all-zero corruption


def test_expnode_tiny_magnitude_not_false_rejected():
    """A component ~1e-200 underflows the raw squared-norm to 0 → a false 'must be nonzero'.
    Pre-scaling keeps the direction and normalizes cleanly."""
    v = np.array([1e-200, 2e-200, 0.0])
    node = ExpNode(node_id="tiny", text="x", timestamp=T0, embedding=v)
    assert np.isclose(np.linalg.norm(node.embedding), 1.0)


def test_expnode_nan_embedding_rejected():
    with pytest.raises(ValueError):
        ExpNode(node_id="n", text="x", timestamp=T0, embedding=np.array([np.nan, 1.0]))


# --------------------------------------------------------------------- plasticity.py
def _two_node_graph():
    g = BondGraph()
    g.add("a", "b", 0.9, T0)
    return g


def test_reinforce_nan_heat_does_not_jump_phi():
    g = _two_node_graph()
    phi_before = g.bonds[("a", "b")].phi
    g.reinforce({"a": np.nan, "b": 0.9}, eta=0.5, phi_max=4.0, t=T0)
    assert g.bonds[("a", "b")].phi == phi_before    # NaN endpoint skipped, not saturated


def test_reinforce_rejects_bad_eta_and_phi_max():
    g = _two_node_graph()
    with pytest.raises(ValueError):
        g.reinforce({"a": 1.0, "b": 1.0}, eta=-0.1, phi_max=4.0, t=T0)
    with pytest.raises(ValueError):
        g.reinforce({"a": 1.0, "b": 1.0}, eta=0.5, phi_max=np.nan, t=T0)


def test_add_rejects_nonpositive_or_nan_phi():
    g = BondGraph()
    with pytest.raises(ValueError):
        g.add("a", "b", 0.9, T0, phi=0.0)
    with pytest.raises(ValueError):
        g.add("a", "b", 0.9, T0, phi=np.nan)


def test_decay_and_prune_reject_nan():
    g = _two_node_graph()
    with pytest.raises(ValueError):
        g.decay(np.nan, half_life_days=10.0)
    with pytest.raises(ValueError):
        g.prune(np.nan)


def test_from_semantic_sums_duplicate_coo_entries():
    """An unsummed COO with the same (i, j) twice must not double-count into two bonds."""
    W = sp.coo_matrix((np.array([0.4, 0.5]), (np.array([0, 0]), np.array([1, 1]))), shape=(2, 2))
    g = BondGraph.from_semantic(W, ["a", "b"], T0)
    assert len(g) == 1
    assert g.bonds[("a", "b")].semantic == pytest.approx(0.9)


# --------------------------------------------------------------------- heat.py
def test_heatfield_rejects_nan_time_and_injection():
    hf = HeatField(n=2)
    with pytest.raises(ValueError):
        hf.evolve(np.nan, kernel=None)
    with pytest.raises(ValueError):
        hf.inject(0, np.nan)


def test_heatkernel_rejects_overflowing_degree():
    # Node 0's degree is the sum of two ~1e308 bonds → +inf; unguarded this poisons the
    # whole normalized Laplacian with NaN. Must fail loudly instead.
    W = sp.csr_matrix(np.array([[0.0, 1e308, 1e308],
                                [1e308, 0.0, 0.0],
                                [1e308, 0.0, 0.0]]))
    with pytest.raises(ValueError):
        HeatKernel(W)                               # degree overflow → NaN through the kernel


# --------------------------------------------------------------------- novelty.py
def test_assess_rejects_zero_k_and_nan_candidate():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        assess(np.array([1.0, 0.0]), A, None, tau=0.3, k_nearest=0)
    with pytest.raises(ValueError):
        assess(np.array([np.nan, 0.0]), A, None, tau=0.3)


def test_assess_clamps_self_dot_so_novelty_stays_in_range():
    """A vector whose stored norm drifted slightly can dot >1 with itself; ν must not go <0."""
    A = np.array([[1.0000001, 0.0]])                # not perfectly unit-norm
    res = assess(np.array([1.0, 0.0]), A, None, tau=0.3)
    assert res.novelty >= 0.0


# --------------------------------------------------------------------- engram.py
def test_ledger_rejects_bad_min_membrane_size():
    with pytest.raises(ValueError):
        EngramLedger(min_membrane_size=0)


def test_engram_id_numeric_sort_survives_past_999():
    """'e1000' < 'e999' lexically; birth-order sort must place e1000 after e999."""
    assert _id_num("e1000") > _id_num("e999")
    assert sorted(["e1000", "e999", "e2"], key=_id_num) == ["e2", "e999", "e1000"]


# --------------------------------------------------------------------- forgetting.py
def test_sweep_rejects_nan_phi_break():
    g = _two_node_graph()
    with pytest.raises(ValueError):
        sweep(g, ["a", "b"], ever_bonded=set(), phi_break=np.nan, t=T0)


def test_sweep_dedups_repeated_active_ids():
    """A duplicated active_id must not schedule the same node for detachment twice."""
    g = BondGraph()
    g.add("a", "b", 0.9, T0)
    g.prune(2.0)                                     # break the only bond → both isolated
    detach, _ = sweep(g, ["a", "a", "b"], ever_bonded={"a", "b"}, phi_break=0.5, t=T0)
    assert detach == ["a", "b"]                      # 'a' appears once despite the dup
