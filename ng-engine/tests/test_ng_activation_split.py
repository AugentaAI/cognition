"""A recall's weight split equally across the notes it credits.

With `activation_split="equal"` each DISTINCT recorded id gets weight / n, n = distinct ids in
the activation record. A repeated id takes one share, an id that does not resolve forfeits its
share (so the divisor never depends on fold-time state), and a reborn cold node takes one.
`"per_note"` (the library default) is the old rule, pinned to the additive baseline in
`test_ng_heat_capacity.py`."""
from __future__ import annotations

from datetime import timedelta

import pytest

from cognition.ng_engine.contract import Activation
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import T0, planted_nodes

CFG = dict(k=3, min_semantic=0.3, phi_break=0.15, heat_half_life_days=21.0,
           consolidate_every_days=7.0, membrane_fold="flat")


def _nodes():
    return planted_nodes(n_membranes=2, per_membrane=5, dim=24, spread=0.18, seed=11)[0]


def _injected(state):
    return [dict(e.injected) for e in state.chronicle.by_stage("heat")]


def test_equal_split_gives_each_distinct_recorded_id_one_share():
    nodes = _nodes()
    t = max(n.timestamp for n in nodes) + timedelta(hours=1)
    act = Activation(timestamp=t, weight=1.0,
                     node_ids=["m0n00", "m0n01", "m0n02", "m0n00", "ghost"])
    st = replay(nodes, [act], t + timedelta(hours=1), NGConfig(**CFG, activation_split="equal"))
    (got,) = _injected(st)
    # Four distinct ids: the repeat takes no second share, the orphan forfeits its quarter.
    assert got == pytest.approx({"m0n00": 0.25, "m0n01": 0.25, "m0n02": 0.25})
    assert st.chronicle.by_stage("heat")[0].orphaned == ["ghost"]


def test_a_notes_share_does_not_grow_when_other_credited_notes_are_gone():
    """a rebuild after retractions must not hand the missing notes' shares to
    the survivor. The same record credits m0n00 with 1/3 whether or not the others resolve."""
    nodes = _nodes()
    t = max(n.timestamp for n in nodes) + timedelta(hours=1)
    cfg = NGConfig(**CFG, activation_split="equal")
    full = replay(nodes, [Activation(timestamp=t, weight=1.0, node_ids=["m0n00", "m0n01", "m0n02"])],
                  t + timedelta(hours=1), cfg)
    gone = replay(nodes, [Activation(timestamp=t, weight=1.0, node_ids=["m0n00", "gone-1", "gone-2"])],
                  t + timedelta(hours=1), cfg)
    # The chronicle rounds each amount to 4 decimals.
    assert _injected(full)[0]["m0n00"] == _injected(gone)[0]["m0n00"] == pytest.approx(1 / 3, abs=1e-4)


def test_per_note_is_the_default_and_gives_each_entry_the_full_weight():
    nodes = _nodes()
    t = max(n.timestamp for n in nodes) + timedelta(hours=1)
    act = Activation(timestamp=t, weight=0.25, node_ids=["m0n00", "m0n01", "m0n02"])
    assert NGConfig().activation_split == "per_note"
    st = replay(nodes, [act], t + timedelta(hours=1), NGConfig(**CFG))
    assert _injected(st) == [pytest.approx({"m0n00": 0.25, "m0n01": 0.25, "m0n02": 0.25})]


def test_a_reborn_node_takes_one_share():
    """Rebirth happens before the deposit, so a cold node a recall reaches is credited like an
    active one (same scenario as the pipeline's rebirth test: every bond decays by day 35)."""
    nodes = _nodes()
    act = Activation(timestamp=T0 + timedelta(days=37), weight=1.0, node_ids=["m1n00", "m1n01"])
    st = replay(nodes, [act], T0 + timedelta(days=40),
                NGConfig(**{**CFG, "bond_half_life_days": 10.0}, activation_split="equal"))
    profile = st.chronicle.by_stage("heat")[0]
    assert profile.reborn == ["m1n00", "m1n01"]
    assert profile.injected == pytest.approx({"m1n00": 0.5, "m1n01": 0.5})


def test_equal_split_composes_with_the_capacity():
    """Capped, the batch's raw total is the recall's weight, so a hundred-note recall saturates
    exactly as a one-note recall of the same weight would."""
    nodes = _nodes()
    t = max(n.timestamp for n in nodes) + timedelta(hours=1)
    ids = [n.node_id for n in nodes if n.node_id.startswith("m0")]
    wide = Activation(timestamp=t, weight=1.0, node_ids=ids)
    narrow = Activation(timestamp=t, weight=1.0, node_ids=ids[:1])
    cfg = NGConfig(**CFG, activation_split="equal", heat_capacity_per_node=4.0)
    a = replay(nodes, [wide], t + timedelta(hours=1), cfg)
    b = replay(nodes, [narrow], t + timedelta(hours=1), cfg)
    # The field totals, not the chronicle: `HeatEventProfile` rounds each node to 4 decimals.
    assert a.heat.total == pytest.approx(b.heat.total, rel=1e-12)


def test_activation_split_is_validated():
    with pytest.raises(ValueError):
        NGConfig(activation_split="proportional")


def test_equal_split_divides_by_the_recorded_weights():
    """a ranked record's share is its weight over the record's summed weight, an
    orphan's weight included, so the recall still deposits at most its weight."""
    nodes = _nodes()
    t = max(n.timestamp for n in nodes) + timedelta(hours=1)
    act = Activation(timestamp=t, weight=1.0, node_ids=["m0n00", "m0n01", "ghost"],
                     node_weights=[1.0, 0.5, 0.5])
    st = replay(nodes, [act], t + timedelta(hours=1), NGConfig(**CFG, activation_split="equal"))
    assert _injected(st) == [pytest.approx({"m0n00": 0.5, "m0n01": 0.25})]


def test_a_repeated_id_keeps_its_first_weight_under_the_equal_split():
    nodes = _nodes()
    t = max(n.timestamp for n in nodes) + timedelta(hours=1)
    act = Activation(timestamp=t, weight=1.0, node_ids=["m0n00", "m0n01", "m0n00"],
                     node_weights=[1.0, 1.0, 0.25])
    st = replay(nodes, [act], t + timedelta(hours=1), NGConfig(**CFG, activation_split="equal"))
    assert _injected(st) == [pytest.approx({"m0n00": 0.5, "m0n01": 0.5})]


def test_per_note_scales_each_entry_by_its_weight():
    nodes = _nodes()
    t = max(n.timestamp for n in nodes) + timedelta(hours=1)
    act = Activation(timestamp=t, weight=0.5, node_ids=["m0n00", "m0n01"],
                     node_weights=[1.0, 0.5])
    st = replay(nodes, [act], t + timedelta(hours=1), NGConfig(**CFG))
    assert _injected(st) == [pytest.approx({"m0n00": 0.5, "m0n01": 0.25})]


def test_unit_weights_deposit_exactly_what_no_weights_do():
    """A record that weighs every id 1 is the unweighted record, bit for bit, under both splits."""
    nodes = _nodes()
    t = max(n.timestamp for n in nodes) + timedelta(hours=1)
    ids = ["m0n00", "m0n01", "m0n02"]
    for split in ("per_note", "equal"):
        cfg = NGConfig(**CFG, activation_split=split)
        plain = replay(nodes, [Activation(timestamp=t, weight=0.3, node_ids=ids)],
                       t + timedelta(hours=1), cfg)
        unit = replay(nodes, [Activation(timestamp=t, weight=0.3, node_ids=ids,
                                         node_weights=[1.0] * 3)], t + timedelta(hours=1), cfg)
        assert plain.heat.total == unit.heat.total


@pytest.mark.parametrize("weights", [[1.0], [1.0, 0.0], [1.0, -1.0], [1.0, float("nan")]])
def test_node_weights_are_validated(weights):
    t = max(n.timestamp for n in _nodes())
    with pytest.raises(ValueError):
        Activation(timestamp=t, weight=1.0, node_ids=["a", "b"], node_weights=weights)
