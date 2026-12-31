"""Saturating heat deposits and the engram heat share.

`HeatField.deposit` with a capacity M maps the field's total H to M - (M - H) * exp(-A / M) for
a batch of raw total A. Pinned here: the bound, the cold-field linearity, order independence
within and across batches, the at-capacity no-op, and that an uncapped field is the old additive
one to the bit. Then the pipeline (every injection saturates, a recall is one batch) and the
client-facing `heat_share`."""
from __future__ import annotations

import math
from datetime import timedelta

import numpy as np
import pytest

from cognition.ng_engine.application import run_job
from cognition.ng_engine.contract import Activation
from cognition.ng_engine.heat import HeatField, heat_share
from cognition.ng_engine.persistence import _node_to_dict
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import T0, duplicate_of, novel_in_membrane, planted_nodes


def _field(h):
    f = HeatField(len(h))
    f.h = np.asarray(h, dtype=np.float64)
    return f


def test_uncapped_deposit_is_plain_inject_to_the_bit():
    a, b = _field([0.1, 0.2, 0.3]), _field([0.1, 0.2, 0.3])
    got = a.deposit([0, 2, 0], [0.7, 1e-9, 0.25])
    for i, x in zip([0, 2, 0], [0.7, 1e-9, 0.25]):
        b.inject(i, x)
    assert got == [0.7, 1e-9, 0.25]
    assert a.h.tobytes() == b.h.tobytes()


def test_capped_total_follows_the_exponential_and_stays_below_capacity():
    f = _field([1.0, 1.0, 0.0, 0.0])
    M = 10.0
    got = f.deposit([2, 3], [30.0, 10.0], capacity=M)
    assert f.total == pytest.approx(M - (M - 2.0) * math.exp(-40.0 / M), rel=1e-12)
    assert f.total < M
    # Proportional split: 3:1 raw stays 3:1 received.
    assert got[0] == pytest.approx(3 * got[1], rel=1e-12)
    for _ in range(50):                                   # a flood still never reaches M
        f.deposit([0], [1e6], capacity=M)
        assert f.total <= M


def test_cold_field_deposit_is_nearly_additive():
    f = _field(np.zeros(100))
    got = f.deposit([0], [1.0], capacity=1e6)
    assert got[0] == pytest.approx(1.0, rel=1e-6)


def test_deposits_compose_into_one_batch_whatever_the_order():
    M = 5.0
    one = _field([0.5, 0.0, 0.0])
    one.deposit([1, 2], [2.0, 3.0], capacity=M)
    two = _field([0.5, 0.0, 0.0])
    two.deposit([2], [3.0], capacity=M)
    two.deposit([1], [2.0], capacity=M)
    assert two.total == pytest.approx(one.total, rel=1e-12)
    # Within a batch, swapping the order of positions does not move heat between them.
    p = _field([0.0, 0.0])
    q = _field([0.0, 0.0])
    p.deposit([0, 1], [1.0, 1.0], capacity=M)
    q.deposit([1, 0], [1.0, 1.0], capacity=M)
    assert p.h.tobytes() == q.h.tobytes()


def test_full_field_receives_nothing_and_inputs_are_validated():
    f = _field([3.0, 3.0])
    assert f.deposit([0, 1], [1.0, 1.0], capacity=5.0) == [0.0, 0.0]
    assert f.total == 6.0
    with pytest.raises(ValueError):
        f.deposit([0], [-1.0], capacity=5.0)
    with pytest.raises(ValueError):
        f.deposit([0], [float("nan")])
    with pytest.raises(ValueError):                         # inf * 0 would be NaN in the split
        f.deposit([0], [float("inf")], capacity=5.0)
    assert f.deposit([], [], capacity=0.0) == []            # an empty batch never judges M
    with pytest.raises(ValueError):
        f.deposit([0], [1.0], capacity=0.0)
    with pytest.raises(ValueError):
        NGConfig(heat_capacity_per_node=0.0)
    with pytest.raises(ValueError):
        NGConfig(heat_capacity_per_node=float("inf"))
    for bad in ("4", True):                                 # JSON cfg arrives verbatim
        with pytest.raises(ValueError):
            NGConfig(heat_capacity_per_node=bad)


def _nodes():
    return planted_nodes(n_membranes=3, per_membrane=8, dim=24, spread=0.18, seed=11)[0]


def _recalls(nodes, n=60, width=12):
    """Heavy recall traffic: each activation credits `width` notes at weight 1."""
    t_last = max(x.timestamp for x in nodes)
    ids = [x.node_id for x in nodes]
    return [Activation(timestamp=t_last + timedelta(hours=1 + i), weight=1.0,
                       node_ids=ids[(i * 5) % len(ids):][:width] or ids[:width])
            for i in range(n)]


def test_pipeline_capacity_bounds_total_heat_under_recall_flood():
    nodes = _nodes()
    acts = _recalls(nodes)
    t_now = acts[-1].timestamp + timedelta(hours=1)
    free = replay(nodes, acts, t_now, NGConfig())
    capped = replay(nodes, acts, t_now, NGConfig(heat_capacity_per_node=2.0))
    assert free.heat.total > 2.0 * free.n_active               # the flood overfills uncapped
    # Capacity is judged at each deposit; detachment afterwards can lower n_active below the
    # count that deposit saw, so bound by every node ever admitted (active or cold).
    assert capped.heat.total <= 2.0 * (capped.n_active + len(capped.cold))
    # The chronicle records what each recall actually DEPOSITED, not its raw weight x ids (an id
    # merged into another node is credited to that node, so compare per event, not per node).
    events = [e for e in capped.chronicle.entries if type(e).__name__ == "HeatEventProfile"]
    raw = [len(a.node_ids) * a.weight for a in acts]
    assert len(events) == len(raw)
    assert all(sum(e.injected.values()) <= r + 1e-9 for e, r in zip(events, raw))
    assert sum(events[-1].injected.values()) < raw[-1]


def test_uncapped_config_preserves_the_additive_heat_field():
    """Pin additive heat by value for a scenario with an alias recall, orphan IDs,
    a repeated ID and two rebirths. Rounding can vary across platforms.
    `test_uncapped_deposit_is_plain_inject_to_the_bit` checks individual deposits."""
    nodes, gt = planted_nodes(n_membranes=2, per_membrane=5, dim=24, spread=0.18, seed=11)
    extra = [duplicate_of(nodes[0], "dup-a0", T0 + timedelta(days=10)),
             novel_in_membrane(nodes, 0, gt, "nova", T0 + timedelta(days=12), seed=9)]
    acts = [Activation(timestamp=T0 + timedelta(days=d), node_ids=ids, weight=w)
            for d, ids, w in [(3, ["m0n00", "m0n01"], 1.5),
                              (8, ["ghost-1", "m0n04"], 1.0),
                              (14, ["dup-a0", "m0n02", "m0n00"], 0.25),
                              (37, ["m1n01", "m0n00", "m1n00", "ghost-2", "m1n01", "dup-a0"], 1.0)]]
    cfg = NGConfig(k=3, min_semantic=0.3, phi_break=0.15, heat_half_life_days=21.0,
                   consolidate_every_days=7.0, membrane_fold="flat", bond_half_life_days=10.0)
    st = replay(nodes + extra, acts, T0 + timedelta(days=40), cfg)
    heat = st.chronicle.by_stage("heat")
    assert [list(e.reborn) for e in heat] == [[], [], [], ["m1n01", "m1n00"]]
    assert [list(e.orphaned) for e in heat] == [[], ["ghost-1"], [], ["ghost-2"]]
    assert [dict(sorted(e.injected.items())) for e in heat] == [
        {"m0n00": 1.5, "m0n01": 1.5}, {"m0n04": 1.0}, {"m0n00": 0.5, "m0n02": 0.25},
        {"m0n00": 2.0, "m1n00": 1.0, "m1n01": 2.0}]
    assert st.ids == ["m0n00", "m0n01", "m0n02", "m0n04", "m1n04", "nova", "m1n01", "m1n00"]
    np.testing.assert_allclose(st.heat.h, [
        1.1276276430546899, 0.7846023668254651, 0.8938284549231602, 0.8510927262079376,
        0.8316021380830696, 0.4872023006805842, 0.9643470422863978, 1.075212935543397],
        rtol=1e-7, atol=0)


def test_an_unresolvable_recall_before_any_node_is_a_no_op_when_capped():
    """with no active node the capacity is 0, and an activation none of whose
    ids resolve must stay the no-op it is uncapped, not fail every fold of the scope."""
    nodes = _nodes()
    t0 = min(x.timestamp for x in nodes)
    early = Activation(timestamp=t0 - timedelta(hours=1), node_ids=["nope"])
    t_now = max(x.timestamp for x in nodes)
    capped = replay(nodes, [early], t_now, NGConfig(heat_capacity_per_node=4.0))
    assert capped.chronicle.by_stage("heat")[0].orphaned == ["nope"]


def test_heat_share_is_a_fraction_of_the_whole_field():
    assert heat_share(2.0, 8.0) == 0.25
    assert heat_share(1.0, 0.0) == 0.0
    assert heat_share(9.0, 8.0) == 1.0                         # clipped, never above 1
    nodes = _nodes()
    acts = _recalls(nodes, n=20)
    t_now = acts[-1].timestamp + timedelta(days=1)
    job = {"prev_snapshot": None,
           "exp_nodes": [{**_node_to_dict(x), "embedding": [float(v) for v in x.embedding]}
                         for x in nodes],
           "activations": [{"timestamp": a.timestamp.isoformat(), "node_ids": a.node_ids,
                            "weight": a.weight} for a in acts],
           "t_now": t_now.isoformat(), "cfg": {"heat_capacity_per_node": 4.0}}
    result = run_job(job)
    shares = [e["heat_share"] for e in result["engrams"]]
    assert shares and all(0.0 <= s <= 1.0 for s in shares)
    assert sum(shares) <= 1.0 + 1e-9
    total = sum(result["snapshot"]["heat"]["h"])          # the persisted field, not the summary
    assert total == pytest.approx(result["summary"]["total_heat"], abs=1e-3)
    assert total <= 4.0 * len(result["snapshot"]["ids"]) + 1e-9
    # Client-facing only: the digested snapshot does not carry it.
    assert all("heat_share" not in e for e in result["snapshot"]["ledger"]["engrams"].values())
