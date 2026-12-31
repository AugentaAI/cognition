"""Yield-matrix terminal routing at engram typing.

The rule: the memory class a trajectory yields depends on how it ENDED.
A procedural 'how-to' must NOT be minted from a run that did not succeed — a failed attempt is a
forward caution (prospective), an abandoned one a bare event (episodic). Off by default: with
terminal telemetry absent (or the flag off), typing == the plain majority vote (back-compatible).
"""
from datetime import datetime, timedelta, timezone

import pytest

from cognition.ng_engine.contract import ExpNode
from cognition.ng_engine.engram import (_dominant_terminal, _majority_class, _route_by_terminal,
                                     _typed_memory_class)
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import planted_nodes, reheat_schedule


# --------------------------------------------------------------------- unit: routing table
def test_route_by_terminal_only_touches_procedural():
    assert _route_by_terminal("procedural", "resolved") == "procedural"
    assert _route_by_terminal("procedural", "failed") == "prospective"      # not a reusable recipe
    assert _route_by_terminal("procedural", "abandoned") == "episodic"      # a bare recorded attempt
    assert _route_by_terminal("procedural", "handed-off") == "procedural"   # someone continues it
    # non-procedural base classes are never rerouted
    for base in ("semantic", "episodic", "prospective"):
        for term in ("resolved", "failed", "abandoned", "handed-off", ""):
            assert _route_by_terminal(base, term) == base


def test_dominant_terminal_majority_and_empty():
    ids = ["a", "b", "c", "d"]
    assert _dominant_terminal(ids, {"a": "failed", "b": "failed", "c": "resolved", "d": ""}) == "failed"
    assert _dominant_terminal(ids, None) == ""
    assert _dominant_terminal(ids, {"a": "", "b": ""}) == ""                # all unknown => neutral


def test_typed_class_no_terminal_equals_majority_vote():
    cls = {"a": "procedural", "b": "procedural", "c": "semantic"}
    assert _typed_memory_class(["a", "b", "c"], cls, None) == _majority_class(["a", "b", "c"], cls)


def test_typed_class_reroutes_failed_procedural():
    cls = {"a": "procedural", "b": "procedural", "c": "procedural"}
    term = {"a": "failed", "b": "failed", "c": "resolved"}                  # majority failed
    assert _majority_class(["a", "b", "c"], cls) == "procedural"
    assert _typed_memory_class(["a", "b", "c"], cls, term) == "prospective"


# --------------------------------------------------------------------- integration
def _procedural_membrane(terminal: str):
    nodes, gt = planted_nodes(n_membranes=1, per_membrane=6, dim=24, spread=0.5, seed=4)
    framed = [ExpNode(node_id=n.node_id, text=n.text, timestamp=n.timestamp, embedding=n.embedding,
                      frame={"class": "procedural", "terminal_state": terminal}) for n in nodes]
    acts = reheat_schedule([n.node_id for n in nodes[:3]], nodes[0].timestamp, 5.0, 6)
    t_now = nodes[-1].timestamp + timedelta(days=40)
    return framed, acts, t_now


def _living_classes(state):
    return sorted(e.memory_class for e in state.engrams() if e.status != "forgotten")


def test_failed_procedure_not_minted_as_procedural_when_routing_on():
    framed, acts, t_now = _procedural_membrane("failed")
    off = replay(framed, acts, t_now, NGConfig(terminal_routing=False))
    on = replay(framed, acts, t_now, NGConfig(terminal_routing=True))
    assert "procedural" in _living_classes(off)          # the bug: failed how-to certified as reusable
    assert "procedural" not in _living_classes(on)        # routing fixes it
    assert "prospective" in _living_classes(on)           # → a forward caution instead


def test_resolved_procedure_stays_procedural():
    framed, acts, t_now = _procedural_membrane("resolved")
    on = replay(framed, acts, t_now, NGConfig(terminal_routing=True))
    assert "procedural" in _living_classes(on)            # a succeeded how-to IS a reusable procedure


def test_routing_off_by_default_is_identical():
    framed, acts, t_now = _procedural_membrane("failed")
    default = replay(framed, acts, t_now, NGConfig())
    explicit_off = replay(framed, acts, t_now, NGConfig(terminal_routing=False))
    assert _living_classes(default) == _living_classes(explicit_off) == ["procedural"]
