"""The retention probe reaches no durable state, so the fold path skips it.

Step 4 of a consolidation can resolve the bottom m + 1 Laplacian eigenpairs of the heat kernel to
read ONE value, lambda_m, set the probe time `t_ref` from it, and propagate an impulse from every
membrane's core to `t_ref`. The fractions that stay inside are each membrane's `retention`, which
lands in the chronicle's `ConsolidationProfile` and nowhere else: the snapshot stores no chronicle,
`run_job` returns no consolidation entry, its tick records read no retention, and the membranes
were formed in step 3, before the probe runs. Measured, that eigensolve was 94-97% of a capped fold,
so the probe now runs only for a caller that asks for it (`replay(..., retention_probe=True)`).

What is pinned here: with the probe on, it can be perturbed freely and nothing a pass stores
moves -- the snapshot digest and text, the engrams, the ticks, the lineage, the summary and the
trajectories, through a genesis and a resume alike; and the application entry point, `run_job`,
never runs it and stores exactly what a probing fold stores. Every perturbation is checked to have
FIRED, so a probe that stopped running cannot pass this vacuously; and the same harness, perturbing
a quantity that IS durable, must see the change, so it cannot pass by comparing nothing.
"""
from __future__ import annotations

from datetime import timedelta
from functools import partial

import pytest

from cognition.ng_engine import application as A
from cognition.ng_engine import embedding_source_from
from cognition.ng_engine import persistence
from cognition.ng_engine import pipeline as P
from cognition.ng_engine.application import run_job
from cognition.ng_engine.contract import Activation, ExpNode, iso
from cognition.ng_engine.heat import HeatKernel
from cognition.ng_engine.persistence import _node_to_dict
from cognition.ng_engine.pipeline import NGConfig, config_dict, replay
from cognition.ng_engine.synthetic import T0
from ng_engine_corpus import clustered_unit_vectors
from test_fold_overheads import CFG as OVERHEADS_CFG
from test_fold_overheads import _scenario as overheads_scenario

#: Compare all persistent outputs of `run_job`.
DURABLE = ("digest", "snapshot_text", "t_last", "summary", "engrams", "skills", "roles",
           "trajectories", "chronicle", "ticks")

#: The cap is what makes m grow with n, so the probe asks for far more than the lazy 32 eigenvalues.
CAPPED_CFG = NGConfig(preserve_distinct_observations=True, heat_capacity_per_node=4.0,
                      activation_split="equal", membrane_token_cap=600)


def _capped_clustered():
    """600 anisotropic clustered claims of 60 tokens over 14 days with daily recalls: the
    synthetic corpus, capped so it forms dozens of membranes."""
    x = clustered_unit_vectors(600, dim=32, clusters=8, seed=3)
    step = timedelta(days=14) / 601
    nodes = [ExpNode(f"n{i:04d}", f"claim {i}", T0 + step * (i + 1), x[i],
                     metadata={"token_count": 60}) for i in range(600)]
    acts = [Activation(T0 + timedelta(days=d, hours=3), [f"n{(37 * d + j) % (40 * d):04d}"
                                                         for j in range(3)], 1.0)
            for d in range(1, 14)]
    return nodes, acts, CAPPED_CFG, T0 + timedelta(days=7), T0 + timedelta(days=14, hours=1)


def _overheads():
    """`test_fold_overheads`' scenario: droplets, promotions, a forgotten topic and a rebirth,
    consolidated daily."""
    nodes, acts = overheads_scenario()
    return nodes, acts, OVERHEADS_CFG, T0 + timedelta(days=8), T0 + timedelta(days=16)


SCENARIOS = {"capped-clustered": _capped_clustered, "fold-overheads": _overheads}


def _rows(nodes):
    return [{**_node_to_dict(x), "embedding": [float(v) for v in x.embedding]} for x in nodes]


def _acts(acts):
    return [{"timestamp": iso(a.timestamp), "node_ids": list(a.node_ids), "weight": a.weight}
            for a in acts]


def _durable(result):
    return {key: result[key] for key in DURABLE}


def _passes(scenario):
    """A genesis to `cut`, then a resume from its snapshot to `end`, both through `run_job` -- the
    application entry point -- returning what each pass keeps."""
    nodes, acts, cfg, cut, end = SCENARIOS[scenario]()
    base = {"cfg": config_dict(cfg), "include_snapshot_dict": False}
    genesis = run_job({**base, "prev_snapshot": None,
                       "exp_nodes": _rows([n for n in nodes if n.timestamp <= cut]),
                       "activations": _acts([a for a in acts if a.timestamp <= cut]),
                       "t_now": iso(cut)})
    resumed = run_job({**base, "prev_snapshot": genesis["snapshot_text"],
                       "prev_digest": genesis["digest"],
                       "embedding_source": embedding_source_from(nodes),
                       "exp_nodes": _rows([n for n in nodes if n.timestamp > cut]),
                       "activations": _acts([a for a in acts if a.timestamp > cut]),
                       "t_now": iso(end)})
    return _durable(genesis), _durable(resumed)


def _probe_on(m):
    """`run_job` as it would run with the probe on: its fold, through `replay` and `resume`."""
    m.setattr(A, "replay", partial(P.replay, retention_probe=True))
    m.setattr(A, "resume", partial(persistence.resume, retention_probe=True))


def _perturb_probe(m, kind):
    """Move the probe's inputs and outputs. `spectrum` triples the mixing eigenvalue the kernel
    hands out (`eigenvalue_at`, whichever rung answers), so the real probe runs at a third of its
    probe time; `constants` also replaces every probe value with one constant. Returns call counts,
    so a test can tell the probe ran."""
    fired = {"eigenvalues": 0, "probes": 0}
    real = HeatKernel.eigenvalue_at

    def scaled(self, index, probe_keys=None):
        fired["eigenvalues"] += 1
        return 3.0 * real(self, index, probe_keys)

    m.setattr(HeatKernel, "eigenvalue_at", scaled)
    if kind == "constants":
        def constant(kernel, labels, sources, t):
            fired["probes"] += 1
            return [0.123] * len(sources)
        m.setattr(P, "membrane_retention_batch", constant)
    else:
        batch = P.membrane_retention_batch

        def counted(kernel, labels, sources, t):
            fired["probes"] += 1
            return batch(kernel, labels, sources, t)
        m.setattr(P, "membrane_retention_batch", counted)
    return fired


def _assert_same(got, want, what):
    for phase, a, b in zip(("genesis", "resume"), got, want):
        for key in DURABLE:
            assert a[key] == b[key], f"{phase}: {what} reached {key!r}"


@pytest.mark.parametrize("kind", ["spectrum", "constants"])
@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_the_probe_reaches_no_durable_state(monkeypatch, scenario, kind):
    with monkeypatch.context() as m:
        _probe_on(m)
        want = _passes(scenario)
        fired = _perturb_probe(m, kind)
        got = _passes(scenario)
    assert fired["eigenvalues"] and fired["probes"], "the perturbation never fired"
    _assert_same(got, want, "the retention probe")


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_the_fold_path_skips_the_probe_and_stores_the_same(monkeypatch, scenario):
    """`run_job` solves no eigenvalue and probes no membrane,
    and what it stores is bit-identical to a fold that ran the probe."""
    with monkeypatch.context() as m:
        _probe_on(m)
        probed = _passes(scenario)
    with monkeypatch.context() as m:
        m.setattr(HeatKernel, "eigenvalues",
                  lambda self, count: pytest.fail("the fold path solved for eigenvalues"))
        m.setattr(HeatKernel, "eigenvalue_at",
                  lambda self, *a, **k: pytest.fail("the fold path asked for the mixing eigenvalue"))
        m.setattr(P, "membrane_retention_batch",
                  lambda *a: pytest.fail("the fold path ran the retention probe"))
        skipped = _passes(scenario)
    _assert_same(skipped, probed, "skipping the retention probe")


def test_the_probe_runs_only_when_asked():
    """The diagnostic still works for a caller that asks: every membrane profile carries its
    retention with the probe on, and none does with it off."""
    nodes, acts, cfg, _, end = _overheads()

    def retention(state):
        return [mb.retention for c in state.chronicle.by_stage("consolidation")
                for mb in c.membranes]

    on = retention(replay(nodes, acts, end, cfg, retention_probe=True))
    off = retention(replay(nodes, acts, end, cfg))
    assert on and all(r is not None and 0.0 <= r <= 1.0 for r in on)
    assert len(off) == len(on) and all(r is None for r in off)


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_the_harness_sees_a_durable_change(monkeypatch, scenario):
    """The guard's own guard: diffusing heat for 1% longer moves the heat field, which the
    snapshot stores, so the comparisons above must see it."""
    want = _passes(scenario)
    real = HeatKernel.propagate
    with monkeypatch.context() as m:
        m.setattr(HeatKernel, "propagate", lambda self, rho, t: real(self, rho, 1.01 * t))
        got = _passes(scenario)
    for a, b in zip(got, want):
        assert a["digest"] != b["digest"]
        assert any(a[key] != b[key] for key in DURABLE if key not in ("digest", "snapshot_text"))
