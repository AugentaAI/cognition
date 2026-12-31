"""NG persistence: snapshot / restore / resume determinism.

The seam that lets an engram space survive across separate neurogenesis computations. The load-
bearing guarantees:
  * JSON round-trip is exact (embeddings restored without re-normalization).
  * Pure identity: resume with no new events and t_now == t_last returns the state unchanged.
  * Continuation ≡ genesis: resuming from a cadence-instant checkpoint reproduces a single
    replay-from-genesis bit-for-bit, INCLUDING a new arrival folded after the checkpoint.
  * The integrity digest catches corruption; resume refuses to run backwards or ingest the past.
"""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from cognition.ng_engine import (Activation, ExpNode, NGConfig, induce_skills,
                             SkillInductionConfig, embedding_source_from, replay, resume,
                             restore, snapshot)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
D = 12
CFG = NGConfig(consolidate_every_days=7.0, kmax=6, min_membrane_size=2)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _block_a(i):   # procedural 'deploy' block: shared dim 0 + unique dim (1+i)
    v = np.zeros(D); v[0] = 1.0; v[1 + i] = 1.0
    return _unit(v)


def _block_b(i):   # semantic 'api' block: shared dim 6 + unique dim (7+i), orthogonal to A
    v = np.zeros(D); v[6] = 1.0; v[7 + i] = 1.0
    return _unit(v)


def _corpus():
    """Six exp-nodes (a0..a2 day0, b0..b1 day0, a3 arrives day10) + a month of recalls."""
    nodes = [
        ExpNode("a0", "run the database migration", T0, _block_a(0),
                frame={"class": "procedural"}),
        ExpNode("a1", "build and push the container image", T0, _block_a(1),
                frame={"class": "procedural"}),
        ExpNode("a2", "roll the deployment to the new image", T0, _block_a(2),
                frame={"class": "procedural"}),
        ExpNode("b0", "the list endpoint paginates via a cursor token", T0, _block_b(0),
                frame={"class": "semantic"}),
        ExpNode("b1", "rate limits are one thousand requests per hour", T0, _block_b(1),
                frame={"class": "semantic"}),
        # a NEW procedural step that arrives after the checkpoint (exercises resume's spark path)
        ExpNode("a3", "post the release notes to the status page", T0 + timedelta(days=10),
                _block_a(3), frame={"class": "procedural"}),
    ]
    acts = []
    for day in [1, 4, 8, 11, 15, 18, 22, 25]:
        ids = ["a0", "a1", "a2"] + (["a3"] if day >= 11 else [])
        acts.append(Activation(T0 + timedelta(days=day), ids))
    for day in [3, 17]:
        acts.append(Activation(T0 + timedelta(days=day), ["b0", "b1"]))
    return nodes, acts


def _proj(state):
    """Canonical projection for equality (floats rounded to absorb only ULP-level noise)."""
    def r(x):
        return round(float(x), 10)
    engrams = sorted(
        (e.engram_id, e.memory_class, e.status, r(e.strength), r(e.peak_strength),
         r(e.permeability), tuple(e.member_ids), len(e.strength_history),
         tuple((t, r(s)) for t, s in e.strength_history))
        for e in state.engrams())
    bonds = sorted(
        (b.a_id, b.b_id, r(b.semantic), r(b.phi), r(b.telemetry), b.reinforcements)
        for b in state.bonds.bonds.values())
    heat = sorted((k, r(v)) for k, v in state.heat_by_id().items())
    return {
        "summary": state.summary(),
        "engrams": engrams,
        "bonds": bonds,
        "heat": heat,
        "cold": sorted(state.cold.nodes),
        "counter": state.ledger._counter,
        "labels": sorted(state.label_of.items()),
        "alias": sorted(state.alias.items()),
    }


def test_json_roundtrip_is_exact():
    nodes, acts = _corpus()
    state = replay(nodes, acts, T0 + timedelta(days=28), CFG)
    d = snapshot(state)
    d2 = json.loads(json.dumps(d))          # survives a real serialization boundary
    assert _proj(restore(d2, embedding_source=embedding_source_from(nodes))) == _proj(state)


def test_restore_reproduces_state():
    nodes, acts = _corpus()
    state = replay(nodes, acts, T0 + timedelta(days=28), CFG)
    assert _proj(restore(snapshot(state), embedding_source=embedding_source_from(nodes))) == _proj(state)


def test_pure_identity_resume_is_a_noop():
    nodes, acts = _corpus()
    state = replay(nodes, acts, T0 + timedelta(days=28), CFG)
    # no new events, t_now == t_last  ⇒  nothing happens, state returns unchanged
    resumed = resume(snapshot(state), [], [], state.t_last, embedding_source=embedding_source_from(nodes))
    assert _proj(resumed) == _proj(state)


def test_continuation_equals_genesis():
    nodes, acts = _corpus()
    t1 = T0 + timedelta(days=7)             # a genesis cadence instant (t0 + 1·cadence)
    t2 = T0 + timedelta(days=28)

    # genesis: one replay straight through to t2
    full = replay(nodes, acts, t2, CFG)

    # checkpoint at t1 (replay_window drops everything after t1), then resume with ONLY the
    # events strictly after t1 — including the new node a3 that arrives on day 10.
    s1 = replay(nodes, acts, t1, CFG)
    new_nodes = [n for n in nodes if n.timestamp > t1]
    new_acts = [a for a in acts if a.timestamp > t1]
    resumed = resume(snapshot(s1), new_nodes, new_acts, t2, embedding_source=embedding_source_from(nodes))

    assert _proj(resumed) == _proj(full)
    # and the second-order artifacts match too
    text = {n.node_id: n.text for n in nodes}
    order = {"a0": 0, "a1": 1, "a2": 2, "a3": 3}
    sk_cfg = SkillInductionConfig(min_epochs_stable=3)
    sk_full = induce_skills(full.ledger, text, cfg=sk_cfg, order_key=order)
    sk_res = induce_skills(resumed.ledger, text, cfg=sk_cfg, order_key=order)
    assert [(s.skill_id, s.steps) for s in sk_full] == [(s.skill_id, s.steps) for s in sk_res]
    assert len(sk_full) >= 1


def test_resume_consolidates_and_advances_epochs():
    nodes, acts = _corpus()
    t1 = T0 + timedelta(days=7)
    s1 = replay(nodes, acts, t1, CFG)
    e0 = s1.epochs
    new_acts = [a for a in acts if a.timestamp > t1]
    new_nodes = [n for n in nodes if n.timestamp > t1]
    resumed = resume(snapshot(s1), new_nodes, new_acts, T0 + timedelta(days=28), embedding_source=embedding_source_from(nodes))
    assert resumed.epochs > e0          # continued computations genuinely consolidate


def test_digest_detects_corruption():
    nodes, acts = _corpus()
    d = snapshot(replay(nodes, acts, T0 + timedelta(days=28), CFG))
    d["epochs"] = d["epochs"] + 1       # tamper
    with pytest.raises(ValueError, match="digest mismatch"):
        restore(d, embedding_source=embedding_source_from(nodes))


def test_resume_refuses_to_run_backwards():
    nodes, acts = _corpus()
    state = replay(nodes, acts, T0 + timedelta(days=28), CFG)
    with pytest.raises(ValueError, match="backwards"):
        resume(snapshot(state), [], [], T0 + timedelta(days=1), embedding_source=embedding_source_from(nodes))


def test_resume_rejects_events_from_the_past():
    nodes, acts = _corpus()
    t1 = T0 + timedelta(days=7)
    s1 = replay(nodes, acts, t1, CFG)
    stale = Activation(T0 + timedelta(days=3), ["a0", "a1"])   # before the checkpoint
    with pytest.raises(ValueError, match="strictly after"):
        resume(snapshot(s1), [], [stale], T0 + timedelta(days=28), embedding_source=embedding_source_from(nodes))


def test_quality_contradiction_fields_and_qualityconfig_round_trip():
    """SCHEMA v3: engram quality/contradiction fields persist, and the nested QualityConfig is
    restored as an object (not a dict) so a post-restore consolidation with the quality pass works."""
    from cognition.ng_engine import QualityConfig
    nodes, acts = _corpus()
    cfg = NGConfig(consolidate_every_days=7.0, kmax=6, min_membrane_size=2,
                     score_quality=True, detect_contradictions=True,
                     quality=QualityConfig(good=0.5))
    s1 = replay(nodes, acts, T0 + timedelta(days=7), cfg)
    snap = snapshot(s1)
    # engram quality/contradiction fields are in the snapshot
    any_e = next(iter(snap["ledger"]["engrams"].values()))
    for k in ("quality", "quality_verdict", "contradiction", "contradiction_split"):
        assert k in any_e
    rs = restore(snap, embedding_source=embedding_source_from(nodes))
    assert isinstance(rs.cfg.quality, QualityConfig) and rs.cfg.quality.good == 0.5
    assert {e.engram_id: e.quality_verdict for e in rs.engrams()} == \
        {e.engram_id: e.quality_verdict for e in s1.engrams()}
    # a resume that consolidates with the quality pass on must NOT raise (cfg.quality is an object)
    later = resume(snap, [], [Activation(T0 + timedelta(days=10), ["a0", "a1"])],
                   T0 + timedelta(days=14), embedding_source=embedding_source_from(nodes))
    assert later.epochs >= s1.epochs


def test_snapshot_settles_pending_deferred_decay():
    """REGRESSION: `decay_deferred` banks decay-days that `phi` does not carry yet, and the
    snapshot schema has NO decay clock -- neither `Bond.decay_clock` nor the graph's accrued
    total is serialized. A snapshot taken mid-interval would therefore persist the UNDECAYED
    phi and restore a bond that quietly owes nothing, losing decay the fold was already
    applying. `snapshot` settles first, so the round-trip is exact whenever a caller takes it
    rather than only when `replay` happens to end on a consolidation tick."""
    from cognition.ng_engine import BondGraph

    nodes, acts = _corpus()
    s = replay(nodes, acts, T0 + timedelta(days=7), CFG)
    assert s.bonds.bonds, "the fixture must produce bonds for this to prove anything"

    # Bank exactly one half-life of decay without writing it, as `_advance` does per event.
    hl = s.cfg.bond_half_life_days
    s.bonds.decay_deferred(hl, hl)
    pending = {k: b.phi for k, b in s.bonds.bonds.items()}

    snap = snapshot(s)
    cols = snap["bonds"]                                  # schema 6: columns
    table = snap["ids"] + cols["extra_ids"]
    assert len(cols["phi"]) == len(pending)
    for a, b, phi in zip(cols["a"], cols["b"], cols["phi"]):
        assert phi == pytest.approx(0.5 * pending[(table[a], table[b])], rel=1e-12), \
            "the snapshot persisted phi with a half-life still pending"

    # ...and the restored graph carries the settled weights, not the pre-decay ones.
    rs = restore(snap, embedding_source=embedding_source_from(nodes))
    for k, b in rs.bonds.bonds.items():
        assert b.phi == pytest.approx(0.5 * pending[k], rel=1e-12)

    # The settle is idempotent, so snapshotting twice stays byte-identical.
    assert json.dumps(snapshot(s), sort_keys=True) == json.dumps(snapshot(s), sort_keys=True)

    # A graph with nothing pending is untouched by a settle (which is every call site today).
    g = BondGraph()
    g.add("x", "y", 0.8, T0)
    before = g.bonds[("x", "y")].phi
    g.settle()
    assert g.bonds[("x", "y")].phi == before
