"""The capped consolidation stage wired into the former.

Off by default and byte-identical while off; on, every membrane holds at most the cap's claim-text
tokens, and the restore, continuation and labelling invariants the uncapped fold keeps still hold.
"""
from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from cognition.ng_engine import (NGConfig, embedding_source_from, replay, restore, resume,
                                 snapshot)
from cognition.ng_engine import pipeline as P
from cognition.ng_engine._kernel import membrane_topology as topology
from cognition.ng_engine.application import run_job
from cognition.ng_engine.persistence import _node_to_dict
from cognition.ng_engine.pipeline import config_dict, form_membranes_for
from cognition.ng_engine.synthetic import planted_nodes
from cognition.ng_engine.volume import token_count_of

CAP = 1000
#: The default config over a planted spread of 0.3: 78 of the 90 claims stay distinct, the former
#: finds the three clusters, and each holds ~2,600 tokens, so the cap has to split all three.
BASE = NGConfig()
CAPPED = replace(BASE, membrane_token_cap=CAP)


def _nodes(per=30, tokens=100, gap_hours=6.0, stamped=True):
    """Three planted clusters of `per` claims; with the stamp, each claim is `tokens` tokens, so a
    cluster holds up to 3,000 and must split under a cap of 1,000."""
    nodes = planted_nodes(n_membranes=3, per_membrane=per, dim=24, spread=0.3, seed=11,
                          arrival_gap_hours=gap_hours)[0]
    if stamped:
        for x in nodes:
            x.metadata["token_count"] = tokens
    return nodes


def _end(nodes):
    return max(x.timestamp for x in nodes) + timedelta(hours=1)


def _volume(state, mb):
    return sum(token_count_of(state.nodes[nid]) for nid in mb.member_ids)


# ---------------------------------------------------------------- off

def test_the_cap_is_off_by_default_and_never_reached(monkeypatch):
    nodes = _nodes()
    before = snapshot(replay(nodes, [], _end(nodes), BASE))
    monkeypatch.setattr(P, "apply_cap", lambda *a, **k: pytest.fail("apply_cap ran with no cap"))
    after = snapshot(replay(nodes, [], _end(nodes), BASE))
    assert after["digest"] == before["digest"]
    assert "membranes_capped" not in replay(nodes, [], _end(nodes), BASE).summary()


def test_the_config_names_the_cap_only_when_it_is_on():
    off = config_dict(BASE)
    assert "membrane_token_cap" not in off and "cosession_beta" not in off
    # beta weighs bonds only inside the capped stage: without a cap it cannot change a fold
    assert config_dict(replace(BASE, cosession_beta=0.5)) == off
    on = config_dict(CAPPED)
    assert on["membrane_token_cap"] == CAP and "cosession_beta" not in on       # 1.0 is the default
    assert config_dict(replace(CAPPED, cosession_beta=0.5))["cosession_beta"] == 0.5


@pytest.mark.parametrize("bad", [0, -5, True, 2.5, "1000"])
def test_the_cap_must_be_a_positive_int(bad):
    with pytest.raises(ValueError):
        NGConfig(membrane_token_cap=bad)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_beta_must_be_finite_and_non_negative(bad):
    with pytest.raises(ValueError):
        NGConfig(cosession_beta=bad)


def test_the_former_needs_the_nodes_to_read_the_cap():
    nodes = _nodes()
    state = replay(nodes, [], _end(nodes), BASE)
    with pytest.raises(ValueError, match="needs the nodes"):
        form_membranes_for(CAPPED, state.bonds.effective_W(state.ids), state.ids)


# ---------------------------------------------------------------- on

@pytest.mark.parametrize("fold", ["recursive", "flat"])
def test_every_membrane_fits_the_cap(fold):
    nodes = _nodes()
    cfg = replace(CAPPED, membrane_fold=fold)
    state = replay(nodes, [], _end(nodes), cfg)
    uncapped = replay(nodes, [], _end(nodes), replace(cfg, membrane_token_cap=None))
    assert max(_volume(uncapped, mb) for mb in uncapped.mset.membranes) > CAP, \
        "the corpus must need the cap for this test to mean anything"
    mset = state.mset
    assert mset.cap_splits and state.summary()["membranes_capped"] == len(mset.cap_splits)
    assert all(_volume(state, mb) <= CAP for mb in mset.membranes)
    assert len(mset.membranes) > len(uncapped.mset.membranes)
    # every claim the former membraned is still membraned, exactly once
    before = sorted(nid for mb in uncapped.mset.membranes for nid in mb.member_ids)
    assert sorted(nid for mb in mset.membranes for nid in mb.member_ids) == before


def test_labels_indices_heat_and_engrams_agree():
    nodes = _nodes()
    state = replay(nodes, [], _end(nodes), CAPPED)
    mset = state.mset
    assert [mb.index for mb in mset.membranes] == list(range(len(mset.membranes)))
    for p, nid in enumerate(state.ids):
        assert state.label_of[nid] == int(mset.labels[p])
    for mb in mset.membranes:
        assert {state.label_of[nid] for nid in mb.member_ids} == {mb.index}
    assert set(state.heat_by_membrane()) <= {mb.index for mb in mset.membranes}
    assert set(state.engram_of_membrane) <= {mb.index for mb in mset.membranes}
    living = [e for e in state.engrams() if e.status != "forgotten"]
    assert living and all(sum(token_count_of(state.nodes[m]) for m in e.member_ids) <= CAP
                          for e in living)


def test_a_part_reports_permeability_on_the_effective_bonds():
    nodes = _nodes()
    state = replay(nodes, [], _end(nodes), CAPPED)
    W = state.bonds.effective_W(state.ids).tocsr()
    bonded = np.flatnonzero(np.asarray(W.sum(axis=1)).ravel() > 0)
    sub, labels = W[np.ix_(bonded, bonded)].tocsr(), state.mset.labels[bonded]
    parts = {s for split in state.mset.cap_splits for s in split["parts"]}
    for mb in state.mset.membranes:
        if mb.index in parts:
            assert mb.permeability == pytest.approx(topology.permeability(sub, labels, mb.index))
            assert mb.core_id in mb.member_ids
            assert all(0.0 <= v <= 1.0 for v in mb.memberships.values())


def test_unstamped_claims_are_capped_by_the_estimate():
    nodes = _nodes(stamped=False)
    cap = 4 * token_count_of(nodes[0])
    state = replay(nodes, [], _end(nodes), replace(BASE, membrane_token_cap=cap))
    assert state.mset.cap_splits
    assert all(_volume(state, mb) <= cap for mb in state.mset.membranes)


def test_run_job_reports_capped_engrams_under_the_cap():
    nodes = _nodes()
    rows = [{**_node_to_dict(x), "embedding": [float(v) for v in x.embedding]} for x in nodes]
    result = run_job({"prev_snapshot": None, "exp_nodes": rows, "activations": [],
                      "t_now": _end(nodes).isoformat(), "cfg": config_dict(CAPPED)})
    assert result["engrams"] and all(e["member_token_volume"] <= CAP for e in result["engrams"])
    assert result["summary"]["membranes_capped"] >= 1


# ---------------------------------------------------------------- restore and continuation

def test_a_restore_reforms_the_same_membranes():
    nodes = _nodes()
    state = replay(nodes, [], _end(nodes), CAPPED)
    back = restore(snapshot(state), embedding_source=embedding_source_from(nodes))
    assert back.cfg.membrane_token_cap == CAP
    assert back._membranes_stale                                   # formed lazily, on first read
    assert [list(mb.member_ids) for mb in back.mset.membranes] == \
           [list(mb.member_ids) for mb in state.mset.membranes]
    assert {nid: int(back.mset.labels[p]) for p, nid in enumerate(back.ids)} == state.label_of
    assert back.summary() == state.summary()


def _persistence_corpus():
    """`test_ng_persistence`'s corpus -- six block-vector claims, a late arrival and a month of
    recalls -- with every claim stamped at 100 tokens and a cap of 250, so its one membrane of six
    has to split. Use the same fixture as the uncapped tests to avoid platform-dependent
    rounding on randomly generated inputs."""
    from test_ng_persistence import CFG, T0, _corpus
    nodes, acts = _corpus()
    for n in nodes:
        n.metadata["token_count"] = 100
    return nodes, acts, replace(CFG, membrane_token_cap=250), T0


def _resume_through(nodes, acts, cfg, cuts, end):
    state = replay(nodes, acts, cuts[0], cfg)
    for lo, hi in zip(cuts, cuts[1:] + [end]):
        state = resume(snapshot(state), [n for n in nodes if lo < n.timestamp <= hi],
                       [a for a in acts if lo < a.timestamp <= hi], hi, cfg,
                       embedding_source=embedding_source_from(nodes))
    return state


def test_continuation_equals_genesis_with_the_cap_on():
    nodes, acts, cfg, t0 = _persistence_corpus()
    end = t0 + timedelta(days=28)
    full = replay(nodes, acts, end, cfg)
    assert full.mset.cap_splits, "the cap must engage for this to mean anything"
    resumed = _resume_through(nodes, acts, cfg, [t0 + timedelta(days=7)], end)
    assert snapshot(resumed)["digest"] == snapshot(full)["digest"]
    assert resumed.summary() == full.summary()


@pytest.mark.parametrize("other", [BASE, replace(BASE, membrane_token_cap=500),
                                   replace(CAPPED, cosession_beta=0.5)])
def test_a_restore_refuses_another_cap(other):
    nodes = _nodes()
    snap = snapshot(replay(nodes, [], _end(nodes), CAPPED))
    with pytest.raises(ValueError, match="membrane_token_cap"):
        restore(snap, cfg=other, embedding_source=embedding_source_from(nodes))


def test_an_uncapped_snapshot_refuses_a_cap():
    nodes = _nodes()
    snap = snapshot(replay(nodes, [], _end(nodes), BASE))
    with pytest.raises(ValueError, match="membrane_token_cap"):
        restore(snap, cfg=CAPPED, embedding_source=embedding_source_from(nodes))


def test_a_multistep_resume_chain_equals_genesis_with_the_cap_on():
    """G2 (test_ng_stability) under the cap: checkpoints at cadence instants, each resumed, end
    where one replay does."""
    nodes, acts, cfg, t0 = _persistence_corpus()
    end = t0 + timedelta(days=28)
    cuts = [t0 + timedelta(days=d) for d in (7, 14)]          # cadence instants (7 days)
    assert snapshot(_resume_through(nodes, acts, cfg, cuts, end))["digest"] == \
        snapshot(replay(nodes, acts, end, cfg))["digest"]


def test_a_continuation_seeds_the_cap_from_the_checkpoint_labels(monkeypatch):
    """the fold hands the checkpoint's labels to the next cap pass. Churn percentages
    on this planted graph vary with the spectral/METIS build (macOS: 5/9 parts kept; Linux:
    2/8), so the quantitative locality regression lives on test_capsplit's fixed chain graph."""
    from cognition.ng_engine._kernel import capsplit
    nodes = _nodes(per=40)
    t1 = nodes[0].timestamp + timedelta(days=21)
    first = replay(nodes, [], t1, CAPPED)
    later = [x for x in nodes if x.timestamp > t1][:6]
    seeds = []
    real = P.apply_cap
    split = capsplit.split_membrane
    split_seeds = []

    def observe_split(w, ids, *args, **kwargs):
        assert kwargs["prev"] == [first.label_of.get(nid, -1) for nid in ids]
        split_seeds.append(kwargs["prev"])
        return split(w, ids, *args, **kwargs)

    def observe(*args, **kwargs):
        seeds.append(dict(kwargs["prev_label_of"]))
        assert not kwargs["recorded"], "a continuation must compute its next split"
        return real(*args, **kwargs)

    monkeypatch.setattr(P, "apply_cap", observe)
    monkeypatch.setattr(capsplit, "split_membrane", observe_split)
    on = resume(snapshot(first), later, [], max(x.timestamp for x in later), CAPPED,
                embedding_source=embedding_source_from(nodes))
    assert first.mset.cap_splits and len(later) == 6
    assert on.mset.cap_splits and on.epochs == first.epochs + 1
    assert seeds == [first.label_of]
    assert split_seeds and any(p >= 0 for prev in split_seeds for p in prev)
    assert all(_volume(on, mb) <= CAP for mb in on.mset.membranes)


def test_a_warm_started_restore_reads_the_recorded_split_without_partitioning(monkeypatch):
    from cognition.ng_engine._kernel import capsplit
    nodes = _nodes(per=40)
    t1 = nodes[0].timestamp + timedelta(days=21)
    first = replay(nodes, [], t1, CAPPED)
    later = [x for x in nodes if x.timestamp > t1][:6]
    on = resume(snapshot(first), later, [], max(x.timestamp for x in later), CAPPED,
                embedding_source=embedding_source_from(nodes))
    assert on.mset.cap_splits
    back = restore(snapshot(on), embedding_source=embedding_source_from(nodes))
    monkeypatch.setattr(capsplit, "split_membrane",
                        lambda *a, **k: pytest.fail("restore re-partitioned recorded parts"))
    assert back._membranes_stale
    assert back.mset.membranes == on.mset.membranes
    assert back.mset.cap_splits == on.mset.cap_splits
    assert back.mset.labels.tolist() == on.mset.labels.tolist()


def test_a_consolidating_resume_forms_capped_membranes_once(monkeypatch):
    nodes = _nodes()
    t1 = nodes[0].timestamp + timedelta(days=7)
    first = replay(nodes, [], t1, CAPPED)
    calls = []
    real = P.apply_cap
    monkeypatch.setattr(P, "apply_cap", lambda *a, **k: calls.append(1) or real(*a, **k))
    on = resume(snapshot(first), [x for x in nodes if x.timestamp > t1], [], _end(nodes), CAPPED,
                embedding_source=embedding_source_from(nodes))
    assert on.mset.cap_splits
    assert len(calls) == on.epochs - first.epochs, "one capped stage per consolidation, no more"
