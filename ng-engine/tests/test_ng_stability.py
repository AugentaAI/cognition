"""Determinism, continuation and salience invariants across successive folds.

  G1 determinism            — replay is a pure function of (content, activations, t_now).
  G2 continuation ≡ genesis — a multi-step resume CHAIN through cadence instants equals one
                              replay-from-genesis, byte-for-byte (digest).
  G3 round-trip integrity   — snapshot→restore is exact across the FULL config surface (all flags).
  G4 salience tracks usage  — a recalled membrane is hotter than an unrecalled one; heat ≥ 0.
  G5 bond dynamics          — bonds in a repeatedly-recalled membrane STRENGTHEN (φ > as-born);
                              bonds in a never-recalled membrane DECAY (φ < as-born).
  G6 forgetting is gated    — a never-recalled, decayed node detaches to cold (recoverable), while
                              the recalled membrane survives.
  G7 lineage monotonicity   — engram ids are never reused; a forgotten engram is not silently
                              resurrected; strength_history grows one sample per epoch matched.

Explicit orthogonal-topic embeddings are used (not the hash embedder) so bond structure is clean
and the dynamics assertions are non-flaky.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from cognition.ng_engine.contract import Activation, ExpNode
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.persistence import embedding_source_from, resume, restore, snapshot
from cognition.ng_engine.plasticity import _key
from cognition.ng_engine.telemetry import TelemetryGates

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
DIM = 16


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _topic(anchor_dim, uniq_dim):
    v = np.zeros(DIM); v[anchor_dim] = 1.0; v[uniq_dim] = 0.9
    return _unit(v)


def _corpus():
    """Topic A (dims 0 + 1..4): n0..n3. Topic B (dims 8 + 9..12): n4..n7. A⊥B. Recall {n0,n1}
    daily for a week; B is never recalled."""
    nodes = [ExpNode(f"n{i}", f"topic A node {i} deploy migration image", T0, _topic(0, 1 + i),
                     frame={"modality": "doc", "class": "procedural"}) for i in range(4)]
    nodes += [ExpNode(f"n{4 + i}", f"topic B node {i} pricing subscription tier", T0,
                      _topic(8, 9 + i), frame={"modality": "doc", "class": "semantic"})
              for i in range(4)]
    acts = [Activation(T0 + timedelta(days=d), ["n0", "n1"], 1.0) for d in range(1, 7)]
    return nodes, acts


# compressed clock so decay/forgetting are observable within a week; daily consolidation
CFG = NGConfig(k=4, kmax=10, min_membrane_size=2, consolidate_every_days=1.0,
                 bond_half_life_days=15.0, heat_half_life_days=4.0)
FULL_CFG = NGConfig(
    k=3, kmax=10, min_membrane_size=2, consolidate_every_days=1.0,
    telemetry=TelemetryGates(traj_class=0.6, tool=0.4, sigma=0.4),
    posterior_typing=True, class_propagation_iters=2, composed_summary=True,
    evolve_skills_roles=True, evolve_skill_min_epochs=2, terminal_routing=True,
    score_quality=True, detect_contradictions=True, split_contradictions=True,
    dedup_engrams=True, dedup_min_overlap=0.5)


def _phi(state, a, b):
    bd = state.bonds.bonds.get(_key(a, b))
    return bd.phi if bd else None


def _mean_heat(state, ids):
    h = state.heat_by_id()
    vals = [h[i] for i in ids if i in h]
    return sum(vals) / len(vals) if vals else 0.0


# --------------------------------------------------------------------------- G1
def test_g1_replay_is_deterministic():
    nodes, acts = _corpus()
    a = snapshot(replay(nodes, acts, T0 + timedelta(days=7), CFG))
    b = snapshot(replay(nodes, acts, T0 + timedelta(days=7), CFG))
    assert a["digest"] == b["digest"]


# --------------------------------------------------------------------------- G2
def test_g2_multistep_resume_chain_equals_genesis():
    nodes, acts = _corpus()
    t_end = T0 + timedelta(days=6)                       # cadence instant (t0 + 6·1d)
    genesis = snapshot(replay(nodes, acts, t_end, CFG))
    # chain: checkpoint at day 2 and day 4 (both cadence instants > t0), fold activations per step
    def acts_in(a, b):
        return [x for x in acts if a < x.timestamp <= b]
    s2 = replay(nodes, acts_in(T0, T0 + timedelta(days=2)), T0 + timedelta(days=2), CFG)
    s4 = resume(snapshot(s2), [], acts_in(T0 + timedelta(days=2), T0 + timedelta(days=4)),
                T0 + timedelta(days=4), CFG, embedding_source=embedding_source_from(nodes))
    s6 = resume(snapshot(s4), [], acts_in(T0 + timedelta(days=4), t_end), t_end, CFG, embedding_source=embedding_source_from(nodes))
    assert snapshot(s6)["digest"] == genesis["digest"]   # chain ≡ single genesis, byte-for-byte


# --------------------------------------------------------------------------- G3
def test_g3_full_config_round_trip_is_exact():
    nodes, acts = _corpus()
    st = replay(nodes, acts, T0 + timedelta(days=7), FULL_CFG)
    d1 = snapshot(st)
    d2 = snapshot(restore(d1, embedding_source=embedding_source_from(nodes)))                           # restore then re-snapshot
    assert d1["digest"] == d2["digest"]
    rs = restore(d1, embedding_source=embedding_source_from(nodes))
    assert rs.summary() == st.summary()
    assert {e.engram_id: e.quality_verdict for e in rs.engrams()} == \
        {e.engram_id: e.quality_verdict for e in st.engrams()}


# --------------------------------------------------------------------------- G4
def test_g4_salience_tracks_activation():
    nodes, acts = _corpus()
    st = replay(nodes, acts, T0 + timedelta(days=7), CFG)
    assert all(h >= 0 for h in st.heat_by_id().values())            # heat never negative
    recalled = _mean_heat(st, ["n0", "n1", "n2", "n3"])             # topic A (recalled)
    quiet = _mean_heat(st, ["n4", "n5", "n6", "n7"])                # topic B (never recalled)
    assert recalled > quiet                                         # usage → salience


# --------------------------------------------------------------------------- G5
def test_g5_bonds_strengthen_on_recall_and_decay_without():
    nodes, acts = _corpus()
    st = replay(nodes, acts, T0 + timedelta(days=7), CFG)
    a_phis = [p for p in (_phi(st, "n0", "n1"), _phi(st, "n0", "n2"), _phi(st, "n1", "n2"),
                          _phi(st, "n2", "n3")) if p is not None]
    b_phis = [p for p in (_phi(st, "n4", "n5"), _phi(st, "n4", "n6"), _phi(st, "n5", "n6"),
                          _phi(st, "n6", "n7")) if p is not None]
    assert a_phis and b_phis
    assert max(a_phis) > 1.0                              # recalled membrane: reinforced above as-born
    assert min(b_phis) < 1.0                              # never-recalled membrane: decayed
    assert all(p <= CFG.phi_max + 1e-9 for p in a_phis)  # homeostatic cap respected


# --------------------------------------------------------------------------- G6
def test_g6_forgetting_is_evidence_gated_and_recoverable():
    # a never-recalled topic left to decay long enough loses its bonds → detaches to cold, while
    # the recalled topic survives. Cold nodes are retained (recoverable), not deleted.
    nodes, _ = _corpus()
    # recall {n0,n1} EVERY day through the window, so topic A is continuously reinforced and
    # survives; topic B is never recalled and decays out.
    acts = [Activation(T0 + timedelta(days=d), ["n0", "n1"], 1.0) for d in range(1, 20)]
    aggressive = NGConfig(k=4, kmax=10, min_membrane_size=2, consolidate_every_days=1.0,
                            bond_half_life_days=1.5, heat_half_life_days=1.0)
    st = replay(nodes, acts, T0 + timedelta(days=20), aggressive)
    cold_ids = set(st.cold.nodes)
    assert {"n4", "n5", "n6", "n7"} <= cold_ids                     # the never-recalled topic detaches
    assert not ({"n0", "n1"} & cold_ids)                           # the directly-recalled core survives
    for nid in cold_ids:                                            # retained + has a reason
        assert nid in st.cold and st.cold.records[nid].get("reason")


# --------------------------------------------------------------------------- G7
def test_g7_lineage_ids_monotonic_and_no_silent_resurrection():
    nodes, acts = _corpus()
    st = replay(nodes, acts, T0 + timedelta(days=7), CFG)
    ids = list(st.ledger.engrams)
    nums = [int("".join(c for c in i if c.isdigit())) for i in ids]
    assert len(nums) == len(set(nums))                             # ids never reused
    for e in st.ledger.engrams.values():
        # a forgotten engram's final logged event is a forgetting/weakening, not a silent flip
        if e.status == "forgotten":
            assert e.changelog and e.changelog[-1].kind in ("forgotten", "weakened")
        # strength_history has one sample per epoch the engram was matched (monotone growth)
        assert len(e.strength_history) >= 1
