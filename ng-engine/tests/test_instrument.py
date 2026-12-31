"""The formation-cost instrumentation contract.

The whole point of `instrument.py` is to measure `replay` without perturbing it, so the
load-bearing test is not "are counters emitted" but "is a profiled fold byte-identical to an
unprofiled one". Everything else here guards the off-by-default and cleanup promises.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from cognition.ng_engine import instrument
from cognition.ng_engine.contract import Activation, ExpNode
from cognition.ng_engine.persistence import snapshot
from cognition.ng_engine.pipeline import NGConfig, replay

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
DIM = 16


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n else v


def _topic(a: int, u: int):
    """A strong topic anchor plus a weak per-node component.

    The anchor has to dominate so same-topic nodes bond (cosine well above `min_semantic`)
    and form a membrane; the weak component keeps nodes distinguishable. The fixture also
    folds at `novelty_tau=0.0` -- with the shipped 0.35 gate these near-identical vectors
    droplet down to one node per topic, leaving no bonds, no membranes, and nothing for the
    structural counters to report.
    """
    v = np.zeros(DIM)
    v[a % 3] = 3.0
    v[3 + (u % (DIM - 3))] = 0.4
    return _unit(v)


def _corpus(n: int = 24):
    nodes = [ExpNode(node_id=f"n{i:03d}", text=f"claim {i} about topic {i % 3}",
                     timestamp=T0 + timedelta(days=i), embedding=_topic(i % 3, i),
                     frame={"class": "semantic"})
             for i in range(n)]
    acts = [Activation(timestamp=T0 + timedelta(days=10), node_ids=["n000", "n003"]),
            Activation(timestamp=T0 + timedelta(days=20), node_ids=["n001"])]
    return nodes, acts, T0 + timedelta(days=n + 5)


def _fold():
    nodes, acts, t_now = _corpus()
    return replay(nodes, acts, t_now, NGConfig(kmax=6, novelty_tau=0.0))


# ----------------------------------------------------------------- off by default

def test_no_profiler_active_by_default():
    assert instrument.active() is None


def test_stage_and_note_are_inert_when_off():
    # Must not raise and must not accumulate anywhere.
    with instrument.stage("nobody-is-listening"):
        pass
    instrument.note("nobody-is-counting", 5.0)
    assert instrument.active() is None


def test_stage_returns_the_shared_null_when_off():
    # Same object every call: the off path allocates nothing.
    assert instrument.stage("a") is instrument.stage("b")


# ----------------------------------------------------------------- the real guarantee

def test_profiling_does_not_change_the_folded_state():
    """Additive-only: the snapshot digest must be identical with and without profiling."""
    plain = snapshot(_fold())
    with instrument.profile():
        profiled = snapshot(_fold())
    assert plain["digest"] == profiled["digest"]
    assert plain == profiled


# ----------------------------------------------------------------- collection

def test_profiled_fold_records_the_named_stages():
    with instrument.profile() as prof:
        state = _fold()
        prof.record_state(state)
    report = prof.report()
    stages = report["stages"]
    for expected in ("arrival", "activation", "consolidate",
                     "consolidate.membrane_formation", "consolidate.engram_reconcile",
                     "consolidate.knn_build_weights", "kernel_eigensolve"):
        assert expected in stages, f"{expected} not timed; stages={sorted(stages)}"
        assert stages[expected]["calls"] >= 1
        assert stages[expected]["seconds"] >= 0.0


def test_activation_counters_track_the_stream():
    with instrument.profile() as prof:
        _fold()
    c = prof.report()["counters"]
    assert c["A_activations"] == 2               # two Activation events in _corpus
    assert c["B_activation_node_ids"] == 3       # 2 ids + 1 id


def test_record_state_populates_the_compute_profile_counters():
    with instrument.profile() as prof:
        state = _fold()
        prof.record_state(state)
    c = prof.report()["counters"]
    assert c["N_active"] == state.n_active
    assert c["E_bonds"] == len(state.bonds)
    assert c["C_epochs"] == state.epochs
    assert c["M_membranes"] == len(state.mset.membranes)
    assert c["D_embedding_dim"] == DIM
    assert c["R_engrams_living"] >= 1
    assert c["R_engrams_ever"] >= c["R_engrams_living"]


def test_report_is_json_able_and_carries_rss():
    with instrument.profile() as prof:
        prof.note("custom", 2.5)
    report = prof.report()
    import json
    json.loads(json.dumps(report))               # must not raise
    assert report["peak_rss_bytes"] > 0
    assert report["counters"]["custom"] == 2.5


def test_peak_rss_is_plausibly_bytes_not_kibibytes():
    """A platform-unit slip here is a silent 1024x error in every memory figure. This
    process holds numpy + scipy, so its RSS cannot plausibly be under 4 MiB."""
    assert instrument.peak_rss_bytes() > 4 * 1024 * 1024


def test_set_overwrites_and_note_accumulates():
    with instrument.profile() as prof:
        prof.note("k", 1.0)
        prof.note("k", 2.0)
        prof.set("j", 9.0)
        prof.set("j", 4.0)
    c = prof.report()["counters"]
    assert c["k"] == 3
    assert c["j"] == 4


# ----------------------------------------------------------------- cleanup

def test_profile_restores_the_previous_profiler():
    with instrument.profile() as outer:
        assert instrument.active() is outer
        with instrument.profile() as inner:
            assert instrument.active() is inner
        assert instrument.active() is outer
    assert instrument.active() is None


def test_profile_restores_on_exception():
    with pytest.raises(RuntimeError):
        with instrument.profile():
            raise RuntimeError("boom")
    assert instrument.active() is None
