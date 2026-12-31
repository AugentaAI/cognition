"""Tests for cognition/ng_engine/forgetting.py — structural forgetting.

Pins down: sweep() prunes bonds strictly below phi_break and detaches only
isolated ever-bonded nodes; ColdStorage keeps detached ExpNodes verbatim with
an audit record; ForgettingProfile renders every decay event; sweep is pure
over the caller's id list.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from cognition.ng_engine.contract import ExpNode, iso
from cognition.ng_engine.forgetting import ColdStorage, sweep
from cognition.ng_engine.interpret import ForgettingProfile
from cognition.ng_engine.plasticity import BondGraph

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
T1 = datetime(2026, 1, 15, tzinfo=timezone.utc)


def _graph(edges):
    """BondGraph from (a, b, phi) triples; semantic fixed at 0.8."""
    g = BondGraph()
    for a, b, phi in edges:
        g.add(a, b, semantic=0.8, t=T0, phi=phi)
    return g


# --------------------------------------------------------------------------- sweep

def test_sweep_prunes_only_bonds_below_phi_break():
    """Claim: a bond is broken iff phi < phi_break (strict); survivors keep their phi
    and the broken pair enters the graveyard so it cannot spontaneously re-form."""
    g = _graph([("a", "b", 0.05), ("b", "c", 0.30), ("c", "d", 0.10)])
    detach, profile = sweep(g, ["a", "b", "c", "d"], ever_bonded={"a", "b", "c", "d"},
                            phi_break=0.10, t=T1)
    # 0.05 < 0.10 breaks; 0.10 is NOT < 0.10 so c—d survives; 0.30 survives.
    assert len(g) == 2
    assert ("a", "b") not in g.bonds
    assert ("b", "c") in g.bonds and ("c", "d") in g.bonds
    assert ("a", "b") in g.graveyard
    assert len(profile.bonds_broken) == 1
    # "a" lost its only bond and was ever bonded -> detached
    assert detach == ["a"]


def test_sweep_broken_bond_profiles_carry_both_ids():
    """Claim: each broken-bond record in the profile names both endpoints so the
    chronicle can account for every severed pair."""
    g = _graph([("x", "y", 0.01), ("p", "q", 0.02), ("q", "r", 0.9)])
    _, profile = sweep(g, ["x", "y", "p", "q", "r"], ever_bonded={"x", "y", "p", "q", "r"},
                       phi_break=0.05, t=T1)
    pairs = {(b["a_id"], b["b_id"]) for b in profile.bonds_broken}
    assert pairs == {("x", "y"), ("p", "q")}
    for b in profile.bonds_broken:
        assert b["a_id"] and b["b_id"]
        assert b["plasticity"] < 0.05


def test_sweep_detaches_only_isolated_and_ever_bonded():
    """Claim: detachment requires BOTH isolation (degree 0 after prune) AND membership
    in ever_bonded — a never-bonded lone founder awaiting company is NOT forgotten."""
    g = _graph([("a", "b", 0.01),      # both isolate after prune
                ("c", "d", 0.9)])      # survives
    active = ["a", "b", "c", "d", "founder"]   # founder never had a bond
    detach, profile = sweep(g, active, ever_bonded={"a", "b", "c", "d"},
                            phi_break=0.1, t=T1)
    assert detach == ["a", "b"]                # sorted, founder excluded
    assert "founder" not in detach
    assert profile.nodes_detached == ["a", "b"]
    # c and d keep their bond, so they are not isolated
    assert "c" not in detach and "d" not in detach


def test_sweep_never_bonded_isolated_node_survives_even_alone():
    """Claim: with an all-lone population and no bonds at all, nothing detaches
    unless a node is recorded in ever_bonded."""
    g = BondGraph()
    detach, profile = sweep(g, ["lone1", "lone2"], ever_bonded=set(),
                            phi_break=0.5, t=T1)
    assert detach == []
    assert profile.quiet


def test_sweep_negative_phi_break_raises():
    """Claim: a negative survival threshold is a contract violation and fails loudly."""
    g = _graph([("a", "b", 0.5)])
    with pytest.raises(ValueError):
        sweep(g, ["a", "b"], ever_bonded={"a", "b"}, phi_break=-0.01, t=T1)
    # the graph was not touched by the failed sweep
    assert len(g) == 1


def test_sweep_profile_metadata():
    """Claim: the profile timestamps the sweep with iso(t) and is stage 'forgetting'."""
    g = _graph([("a", "b", 0.01)])
    detach, profile = sweep(g, ["a", "b"], ever_bonded={"a", "b"}, phi_break=0.1, t=T1)
    assert profile.t == iso(T1) == "2026-01-15T00:00:00Z"
    assert profile.stage == "forgetting"
    assert detach == ["a", "b"]


def test_sweep_is_pure_over_ids():
    """Claim: sweep never mutates the active_ids sequence the caller passed in."""
    g = _graph([("a", "b", 0.01), ("c", "d", 0.9)])
    ids = ["d", "c", "b", "a"]            # deliberately unsorted
    snapshot = list(ids)
    detach, _ = sweep(g, ids, ever_bonded={"a", "b", "c", "d"}, phi_break=0.1, t=T1)
    assert ids == snapshot                # untouched, same order
    assert detach == ["a", "b"]           # detach list is its own (sorted) list
    assert detach is not ids


# --------------------------------------------------------------------------- ColdStorage

def _node(node_id="n1", text="the deploy failed at 3am"):
    rng = np.random.default_rng(7)
    return ExpNode(node_id=node_id, text=text, timestamp=T0,
                   embedding=rng.normal(size=8))


def test_cold_storage_store_take_round_trip_verbatim():
    """Claim: take() returns the exact ExpNode stored — same id, verbatim text, and
    bit-identical (unit-normalized) embedding — and removes it from storage."""
    cs = ColdStorage()
    node = _node()
    emb_before = node.embedding.copy()
    cs.store(node, T1, reason="isolated after prune")
    got = cs.take("n1")
    assert got is node
    assert got.node_id == "n1"
    assert got.text == "the deploy failed at 3am"
    np.testing.assert_array_equal(got.embedding, emb_before)
    assert "n1" not in cs
    assert len(cs) == 0
    assert "n1" not in cs.records         # record cleared on rebirth


def test_cold_storage_records_detached_at_and_reason():
    """Claim: every stored node carries an audit record with detached_at=iso(t)
    and the caller's reason string."""
    cs = ColdStorage()
    cs.store(_node("n2"), T1, reason="lost last bond")
    rec = cs.records["n2"]
    assert rec == {"detached_at": "2026-01-15T00:00:00Z", "reason": "lost last bond"}


def test_cold_storage_contains_and_len():
    """Claim: __contains__ answers by node_id and __len__ counts stored nodes."""
    cs = ColdStorage()
    assert len(cs) == 0
    assert "n1" not in cs
    cs.store(_node("n1"), T1, reason="r")
    cs.store(_node("n2"), T1, reason="r")
    assert "n1" in cs and "n2" in cs and "n3" not in cs
    assert len(cs) == 2


def test_cold_storage_take_missing_raises():
    """Claim: taking a node that was never stored fails loudly (KeyError), not silently."""
    cs = ColdStorage()
    with pytest.raises(KeyError):
        cs.take("ghost")


# --------------------------------------------------------------------------- ForgettingProfile

def test_profile_quiet_when_nothing_decayed():
    """Claim: quiet is True iff no bonds broke, no nodes detached, and no engrams
    weakened/forgot — and describe() then says nothing decayed."""
    p = ForgettingProfile(t="2026-01-15T00:00:00Z")
    assert p.quiet
    assert "nothing decayed" in p.describe()
    assert "2026-01-15T00:00:00Z" in p.describe()


def test_profile_not_quiet_for_each_field():
    """Claim: any single decay field flips quiet to False."""
    t = "2026-01-15T00:00:00Z"
    assert not ForgettingProfile(t=t, bonds_broken=[{"a_id": "a", "b_id": "b"}]).quiet
    assert not ForgettingProfile(t=t, nodes_detached=["a"]).quiet
    assert not ForgettingProfile(t=t, engrams_weakened=["e1"]).quiet
    assert not ForgettingProfile(t=t, engrams_forgotten=["e1"]).quiet


def test_profile_describe_lists_pairs_and_detached_ids():
    """Claim: describe() names each broken pair as 'a—b' and lists detached node ids."""
    p = ForgettingProfile(
        t="2026-01-15T00:00:00Z",
        bonds_broken=[{"a_id": "a", "b_id": "b"}, {"a_id": "c", "b_id": "d"}],
        nodes_detached=["a", "c"],
    )
    text = p.describe()
    assert "2 bond(s) BROKE" in text
    assert "a—b" in text and "c—d" in text
    assert "detached" in text and "cold storage" in text
    assert "a" in text and "c" in text
    assert "nothing decayed" not in text


def test_profile_describe_renders_engram_weakened_and_forgotten():
    """Claim: engrams_weakened and engrams_forgotten both render, with their ids,
    in the describe() narrative."""
    p = ForgettingProfile(
        t="2026-01-15T00:00:00Z",
        engrams_weakened=["eng-w"],
        engrams_forgotten=["eng-f"],
    )
    text = p.describe()
    assert "eng-w" in text and "WEAKENED" in text
    assert "eng-f" in text and "FORGOTTEN" in text
