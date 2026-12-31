"""Typed-telemetry edge kernels: correctness, off-by-default byte-identity,
and that the seam actually bites when a gate is on. The whole point of the seam is that turning
the machinery ON changes nothing until a gate strength is set, and that the composite weight
stays symmetric/nonnegative (PSD-safe) when it is.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from cognition.ng_engine.contract import ExpNode
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import planted_nodes, reheat_schedule
from cognition.ng_engine.telemetry import (TelemetryGates, TrajectoryTelemetry,
                                       telemetry_multiplier)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _tel(**kw):
    return TrajectoryTelemetry(**kw)


# --------------------------------------------------------------------- kernel algebra (K1-K3)
def test_all_gates_off_is_exactly_neutral():
    a = _tel(class_posterior={"procedural": 1.0}, terminal_state="resolved", tools=["git"])
    b = _tel(class_posterior={"episodic": 1.0}, terminal_state="failed", tools=["npm"])
    assert telemetry_multiplier(a, b, TelemetryGates()) == 1.0     # every strength 0 => 1.0


def test_kernels_symmetric_and_nonnegative():
    g = TelemetryGates(traj_class=0.7, terminal=0.5, tool=0.6, temporal_lambda=3.0,
                       provenance=0.4, sigma=0.5)
    a = _tel(class_posterior={"procedural": 0.8, "semantic": 0.2}, terminal_state="resolved",
             tools=["git", "pytest"], timestamp=T0, modality="code", sigma_c={"fix": "x"})
    b = _tel(class_posterior={"semantic": 1.0}, terminal_state="failed", tools=["git"],
             timestamp=T0 + timedelta(days=2), modality="doc", sigma_c={"fix": "y"})
    m_ab = telemetry_multiplier(a, b, g)
    m_ba = telemetry_multiplier(b, a, g)
    assert m_ab == pytest.approx(m_ba)     # symmetric
    assert m_ab >= 0.0                     # nonnegative


def test_absent_signal_is_neutral_even_with_gate_on():
    """K3: a gate that is on but whose signal is missing on either node contributes 1.0 —
    graceful degradation, so a bare (class-only) frame is unaffected by tool/terminal/… gates."""
    bare = _tel()                          # neutral default: semantic, no terminal/tools/…
    g = TelemetryGates(terminal=1.0, tool=1.0, temporal_lambda=5.0, provenance=1.0, sigma=1.0)
    assert telemetry_multiplier(bare, bare, g) == 1.0


def test_class_gate_neutral_for_bare_frame_paired_with_typed():
    """K3 for the class gate specifically: an untyped/bare node (from_frame(None), no class
    signal at all) must not read as a one-hot 'semantic' classification — pairing it with an
    explicitly-typed non-semantic node must stay neutral (1.0), not attenuated."""
    bare = TrajectoryTelemetry.from_frame(None)
    procedural = TrajectoryTelemetry.from_frame({"class": "procedural"})
    assert telemetry_multiplier(bare, procedural, TelemetryGates(traj_class=1.0)) == pytest.approx(1.0)
    # two genuinely-typed, different classes still attenuate
    episodic = TrajectoryTelemetry.from_frame({"class": "episodic"})
    assert telemetry_multiplier(procedural, episodic,
                                 TelemetryGates(traj_class=1.0)) == pytest.approx(0.0)


def test_class_gate_downweights_cross_class():
    proc = _tel(class_posterior={"procedural": 1.0})
    epis = _tel(class_posterior={"episodic": 1.0})
    assert telemetry_multiplier(proc, proc, TelemetryGates(traj_class=1.0)) == pytest.approx(1.0)
    assert telemetry_multiplier(proc, epis, TelemetryGates(traj_class=1.0)) == pytest.approx(0.0)
    assert telemetry_multiplier(proc, epis, TelemetryGates(traj_class=0.5)) == pytest.approx(0.5)


def test_terminal_gate_separates_resolved_from_failed():
    r = _tel(terminal_state="resolved")
    f = _tel(terminal_state="failed")
    ab = _tel(terminal_state="abandoned")
    assert telemetry_multiplier(r, r, TelemetryGates(terminal=1.0)) == pytest.approx(1.0)
    assert telemetry_multiplier(r, f, TelemetryGates(terminal=1.0)) == pytest.approx(0.0)  # contradictory
    assert telemetry_multiplier(r, ab, TelemetryGates(terminal=1.0)) == pytest.approx(0.5)


def test_temporal_kernel_decays_with_gap():
    a = _tel(timestamp=T0)
    near = _tel(timestamp=T0)
    far = _tel(timestamp=T0 + timedelta(days=3))
    assert telemetry_multiplier(a, near, TelemetryGates(temporal_lambda=3.0)) == pytest.approx(1.0)
    assert telemetry_multiplier(a, far, TelemetryGates(temporal_lambda=3.0)) == pytest.approx(np.exp(-1.0))


def test_tool_and_provenance_kernels():
    a = _tel(tools=["git", "pytest"], modality="code")
    b = _tel(tools=["git"], modality="code")
    c = _tel(tools=["npm"], modality="doc")
    assert telemetry_multiplier(a, b, TelemetryGates(tool=1.0)) == pytest.approx(0.5)     # jaccard 1/2
    assert telemetry_multiplier(a, c, TelemetryGates(tool=1.0)) == pytest.approx(0.0)     # disjoint
    assert telemetry_multiplier(a, b, TelemetryGates(provenance=1.0)) == pytest.approx(1.0)  # same modality
    assert telemetry_multiplier(a, c, TelemetryGates(provenance=1.0)) == pytest.approx(0.0)  # differ


def test_from_frame_robust_to_garbage():
    assert TrajectoryTelemetry.from_frame(None).class_posterior == {"semantic": 1.0}
    assert TrajectoryTelemetry.from_frame({"class": "procedural"}).class_posterior == {"procedural": 1.0}
    t = TrajectoryTelemetry.from_frame({"class": "bogus", "terminal_state": "nope", "tools": "notalist"})
    assert t.class_posterior == {"semantic": 1.0} and t.terminal_state == "" and t.tools == []


# --------------------------------------------------------------------- config validation
def test_bad_gate_values_raise():
    with pytest.raises(ValueError):
        NGConfig(telemetry=TelemetryGates(traj_class=1.5))
    with pytest.raises(ValueError):
        NGConfig(telemetry=TelemetryGates(temporal_lambda=-1.0))


# --------------------------------------------------------------------- integration: off-by-default
def _scenario():
    nodes, gt = planted_nodes(n_membranes=3, per_membrane=6, dim=24, spread=0.5, seed=5)
    acts = reheat_schedule([n.node_id for n in nodes[:3]], nodes[0].timestamp, 5.0, 6)
    return nodes, acts, gt


def _summary(state):
    return [(e.engram_id, e.memory_class, e.status, tuple(sorted(e.member_ids)))
            for e in state.engrams()]


def _structure(state):
    """Graph/lineage structure WITHOUT the class label (the label is set by the pre-existing
    frame-typing path, which is orthogonal to the telemetry EDGE gating this phase adds)."""
    return [(e.engram_id, e.status, tuple(sorted(e.member_ids))) for e in state.engrams()]


def test_off_by_default_leaves_the_graph_untouched():
    """With gates off, attaching telemetry frames changes NO graph structure (only the class
    label, via the pre-existing typing path), and EVERY bond's telemetry factor is exactly 1.0 —
    so W_eff = semantic × φ, identical to the semantic-only pipeline."""
    nodes, acts, gt = _scenario()
    framed = [ExpNode(node_id=n.node_id, text=n.text, timestamp=n.timestamp, embedding=n.embedding,
                      frame={"class": "procedural", "terminal_state": "resolved", "tools": ["git"]})
              for n in nodes]
    t_now = nodes[-1].timestamp + timedelta(days=40)
    base = replay(nodes, acts, t_now, NGConfig())
    off = replay(framed, acts, t_now, NGConfig(telemetry=TelemetryGates()))
    assert _structure(base) == _structure(off)             # graph identical (label aside)
    assert all(b.telemetry == 1.0 for b in off.bonds.bonds.values())   # seam is inert when off


def test_replay_deterministic_with_gates_on():
    nodes, acts, gt = _scenario()
    framed = [ExpNode(node_id=n.node_id, text=n.text, timestamp=n.timestamp, embedding=n.embedding,
                      frame={"class": ("procedural" if gt[n.node_id] == 0 else "episodic")})
              for n in nodes]
    t_now = nodes[-1].timestamp + timedelta(days=40)
    cfg = NGConfig(telemetry=TelemetryGates(traj_class=0.9))
    assert _summary(replay(framed, acts, t_now, cfg)) == _summary(replay(framed, acts, t_now, cfg))


# --------------------------------------------------------------------- integration: gate bites, PSD holds
def test_class_gate_attenuates_cross_class_bonds_and_stays_psd():
    """With a class gate on and two classes planted, at least one bond is telemetry-attenuated,
    every bond.telemetry ∈ [0,1], and the effective graph stays symmetric nonnegative (PSD-safe)."""
    nodes, acts, gt = _scenario()
    framed = [ExpNode(node_id=n.node_id, text=n.text, timestamp=n.timestamp, embedding=n.embedding,
                      frame={"class": ("procedural" if gt[n.node_id] == 0 else "episodic")})
              for n in nodes]
    t_now = nodes[-1].timestamp + timedelta(days=40)
    state = replay(framed, acts, t_now, NGConfig(telemetry=TelemetryGates(traj_class=1.0)))
    tvals = [b.telemetry for b in state.bonds.bonds.values()]
    assert all(0.0 <= tv <= 1.0 for tv in tvals)
    assert any(tv < 1.0 for tv in tvals)            # cross-class bonds were attenuated
    W = state.bonds.effective_W(state.ids).toarray()
    assert np.allclose(W, W.T) and (W >= 0).all()   # symmetric nonnegative => L PSD
