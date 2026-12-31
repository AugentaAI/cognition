"""The recursive membrane fold wired into the engine: `NGConfig.membrane_fold`.

This is the integration layer, not the partitioner — `test_ng_membrane_recursive.py` proves the
recursion recovers planted hierarchies on clean graphs, and `test_ng_membrane_flatten.py` proves the
tree projects onto a flat MembraneSet correctly. What is under test HERE is that selecting the fold
through config actually changes what a real `replay` produces, and that the choice survives the
round trip through a snapshot.

The load-bearing test is `test_a_restored_recursive_snapshot_rebuilds_recursive_membranes`. Membrane
formation happens in TWO places — the consolidation and `persistence.restore`, which re-forms
membranes so read-views match the snapshot it loaded — and `label_of` IS persisted while the
MembraneSet is NOT. Those two branching independently fails silently: the restored membranes would
disagree with the labels every consumer keys by, and nothing would raise. Hence one shared
`form_membranes_for`, and hence this test.

Pinned counts (42 active, 6 recursive leaves at depth 2 — what `NGConfig()` now yields — and 3 flat
membranes under the explicit legacy opt-out `membrane_fold="flat"`) are MEASURED against the fixture
defaults, not chosen — see `synthetic.planted_hierarchy_nodes` for the admission and connectedness
constraints that fix them.
"""
from __future__ import annotations

import pytest

from cognition.ng_engine.persistence import (digest, embedding_source_from, restore, resume,
                                           snapshot)
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import planted_hierarchy_nodes


def _corpus():
    nodes, gt = planted_hierarchy_nodes()
    return nodes, gt, nodes[-1].timestamp


def _record(n):
    """A job's exp-node RECORD: the node with its vector (snapshot node dicts carry none)."""
    from cognition.ng_engine.persistence import _node_to_dict
    return {**_node_to_dict(n), "embedding": [float(x) for x in n.embedding]}


def _fold(**cfg_kw):
    nodes, gt, t = _corpus()
    return replay(nodes, [], t, NGConfig(**cfg_kw)), gt


# --------------------------------------------------------------------------- the default

def test_the_recursive_fold_is_the_default():
    """The default former, at the layer a library caller meets it. `NGConfig()` must be the same
    fold as spelling it out — not merely a fold that also builds a tree."""
    assert NGConfig().membrane_fold == "recursive"
    state, _ = _fold()
    assert state.mtree is not None, "the recursive fold must build a tree"
    s = state.summary()
    assert s["membrane_fold"] == "recursive"
    assert s["membrane_depth"] == 2
    assert s["membranes"] == 6
    explicit, _ = _fold(membrane_fold="recursive")
    assert snapshot(state)["digest"] == snapshot(explicit)["digest"]


def test_the_flat_fold_is_the_explicit_legacy_opt_out():
    """The legacy former stays reachable and stays byte-identical to what it always produced."""
    state, _ = _fold(membrane_fold="flat")
    assert state.mtree is None, "the flat fold must not build a tree"
    s = state.summary()
    assert s["membrane_fold"] == "flat"
    assert s["membrane_depth"] == 0
    assert s["membranes"] == 3
    assert s["engrams_living"] == 3


def test_selecting_the_recursive_fold_changes_the_fold():
    """The knob has to reach the partitioner. Same corpus, same admissions, same bonds — a
    different membrane decomposition, and a digest that differs because of it."""
    flat, _ = _fold(membrane_fold="flat")
    rec, _ = _fold(membrane_fold="recursive")

    assert flat.summary()["active_nodes"] == rec.summary()["active_nodes"] == 42
    assert flat.summary()["bonds"] == rec.summary()["bonds"], \
        "the fold must not disturb admission or bonding — only the partition of them"

    assert flat.summary()["membranes"] == 3 and flat.summary()["membrane_depth"] == 0
    assert rec.summary()["membranes"] == 6 and rec.summary()["membrane_depth"] == 2
    assert rec.summary()["membrane_fold"] == "recursive"
    assert snapshot(flat)["digest"] != snapshot(rec)["digest"]


def test_every_recursive_leaf_records_why_it_stopped():
    """A leaf with no reason is a silent truncation. Asserted here too, not only in the
    partitioner's own suite, because the fold is where an operator would meet it."""
    rec, _ = _fold(membrane_fold="recursive")
    assert rec.mtree is not None
    for leaf in rec.mtree.leaves():
        assert leaf.stop_reason, f"{leaf.path} is a leaf with no recorded reason"


def test_the_engram_ledger_follows_the_recursive_partition():
    """The point of wiring it at all: engrams, not just membranes. One living engram per leaf,
    minted through the ordinary reconciliation path."""
    flat, _ = _fold(membrane_fold="flat")
    rec, _ = _fold(membrane_fold="recursive")
    assert flat.summary()["engrams_living"] == flat.summary()["membranes"] == 3
    assert rec.summary()["engrams_living"] == rec.summary()["membranes"] == 6
    for e in rec.ledger.living():
        assert e.member_ids and e.core_id in e.member_ids
        assert e.strength > 0


def test_recursive_walls_are_measured_against_the_whole_graph():
    """The adapter recomputes phi(S) over the full graph rather than inheriting the parent's
    induced-subgraph measurement. Visible end-to-end: sub-regions of a membrane leak MORE than the
    membrane did, because the edges to their siblings are now counted as cut."""
    flat, _ = _fold(membrane_fold="flat")
    rec, _ = _fold(membrane_fold="recursive")
    flat_phi = [m.permeability for m in flat.mset.membranes]
    rec_phi = [m.permeability for m in rec.mset.membranes]
    assert max(rec_phi) > max(flat_phi)
    assert sum(rec_phi) / len(rec_phi) > sum(flat_phi) / len(flat_phi)
    # a leaf that never split is the SAME region the flat fold found, so its wall is unchanged —
    # the correction is a consequence of subdividing, not a blanket offset applied to everything
    unsplit = [m for m in rec.mset.membranes
               if any(round(m.permeability, 6) == round(f, 6) for f in flat_phi)]
    assert unsplit, "no recursive leaf matched a flat membrane; the fixture should keep one whole"


def test_labels_agree_with_membranes_after_a_recursive_fold():
    """`heat_by_membrane` keys by label and the ledger looks heat up by `Membrane.index`, so a
    disagreement misattributes heat to the wrong engram without raising."""
    rec, _ = _fold(membrane_fold="recursive")
    for mb in rec.mset.membranes:
        by_label = {nid for nid, lab in rec.label_of.items() if lab == mb.index}
        assert by_label == set(mb.member_ids), f"membrane {mb.index} disagrees with label_of"
    assert set(rec.heat_by_membrane()) <= {mb.index for mb in rec.mset.membranes}


# ------------------------------------------------------------ the snapshot round trip

def test_a_restored_recursive_snapshot_rebuilds_recursive_membranes():
    """THE test for the second formation site. `restore` re-forms membranes from the restored
    bonds; if it used the flat former over recursively-folded labels the read-views would disagree
    with the persisted `label_of` and nothing would raise."""
    rec, _ = _fold(membrane_fold="recursive")
    d = snapshot(rec)
    back = restore(d, embedding_source=embedding_source_from(rec))

    assert back.cfg.membrane_fold == "recursive", "the snapshot must carry its own fold"
    assert back.summary() == rec.summary()
    assert back.mtree is not None and back.mtree.depth == rec.mtree.depth
    assert [sorted(m.member_ids) for m in back.mset.membranes] == \
           [sorted(m.member_ids) for m in rec.mset.membranes]
    # the invariant that would break silently: restored labels vs restored membranes
    for mb in back.mset.membranes:
        assert {nid for nid, lab in back.label_of.items() if lab == mb.index} == set(mb.member_ids)


@pytest.mark.parametrize("stored,requested", [("flat", "recursive"), ("recursive", "flat")])
def test_restore_rejects_a_different_fold_mode(stored, requested):
    """Re-forming different membranes cannot preserve the snapshot's labels and engram ids."""
    state, _ = _fold(membrane_fold=stored)
    with pytest.raises(ValueError, match="rebuild from source nodes"):
        restore(snapshot(state), cfg=NGConfig(membrane_fold=requested),
                embedding_source=embedding_source_from(state))


@pytest.mark.parametrize("legacy", [False, True])
def test_an_explicit_job_mode_cannot_switch_a_flat_continuation(legacy):
    from cognition.ng_engine.application import run_job
    flat, _ = _fold(membrane_fold="flat")
    saved = snapshot(flat)
    if legacy:
        del saved["cfg"]["membrane_fold"]
        saved["digest"] = digest(saved)
    job = {"prev_snapshot": saved, "exp_nodes": [], "activations": [],
           "t_now": flat.t_last.isoformat(), "cfg": {"k": 5, "membrane_fold": "recursive"},
           "embedder": {"kind": "passthrough"}, "embedding_source": embedding_source_from(flat)}
    with pytest.raises(ValueError, match="incompatible with the snapshot"):
        run_job(job)
    job["cfg"]["membrane_fold"] = "flat"
    result = run_job(job)
    assert result["summary"]["membrane_fold"] == "flat"
    restored = restore(result["snapshot"], embedding_source=embedding_source_from(flat))
    for membrane in restored.mset.membranes:
        assert set(membrane.member_ids) == {
            nid for nid, label in restored.label_of.items() if label == membrane.index}


def test_resume_continues_a_recursive_engram_space():
    """Incremental folds must keep the mode: resume reads the cfg from the snapshot, so a second
    pass may not quietly revert to flat."""
    nodes, _gt, _t = _corpus()
    first, second = nodes[:60], nodes[60:]
    st = replay(first, [], first[-1].timestamp, NGConfig(membrane_fold="recursive"))
    on = resume(snapshot(st), second, [], second[-1].timestamp,
                embedding_source=embedding_source_from(st))

    assert on.cfg.membrane_fold == "recursive"
    assert on.summary()["membrane_fold"] == "recursive"
    assert on.summary()["active_nodes"] >= st.summary()["active_nodes"]
    for mb in on.mset.membranes:
        assert {nid for nid, lab in on.label_of.items() if lab == mb.index} == set(mb.member_ids)


def test_resume_continues_a_flat_engram_space():
    """The opt-out survives an incremental fold too: `resume` with no cfg reads the snapshot's
    former, so a scope deliberately left flat may not drift onto the new default mid-life."""
    nodes, _gt, _t = _corpus()
    first, second = nodes[:60], nodes[60:]
    st = replay(first, [], first[-1].timestamp, NGConfig(membrane_fold="flat"))
    on = resume(snapshot(st), second, [], second[-1].timestamp,
                embedding_source=embedding_source_from(st))

    assert on.cfg.membrane_fold == "flat"
    assert on.summary()["membrane_fold"] == "flat"
    assert on.mtree is None
    for mb in on.mset.membranes:
        assert {nid for nid, lab in on.label_of.items() if lab == mb.index} == set(mb.member_ids)


def test_a_snapshot_written_before_the_fold_existed_restores_flat():
    """A snapshot serialized before `membrane_fold` was a field can only have been folded flat.
    `_cfg_from_dict` has to say so, because the field's own default is now recursive and
    `NGConfig(**cfg)` would otherwise re-form a DIFFERENT partition over the persisted flat
    `label_of` with nothing raising — the same silent desync the test above forces on purpose."""
    flat, _ = _fold(membrane_fold="flat")
    d = snapshot(flat)
    for key in ("membrane_fold", "membrane_min_cluster", "membrane_max_depth",
                "membrane_reattach_dropped"):
        del d["cfg"][key]
    d["digest"] = digest(d)                                  # a legitimately-old snapshot

    back = restore(d, embedding_source=embedding_source_from(flat))
    assert back.cfg.membrane_fold == "flat"
    assert back.summary() == flat.summary()
    for mb in back.mset.membranes:
        assert {nid for nid, lab in back.label_of.items() if lab == mb.index} == set(mb.member_ids)


# --------------------------------------------------------------------------- validation

def test_an_explicit_membrane_count_cannot_be_combined_with_the_recursion():
    """Rejected rather than ignored: the recursion has no single m to fix, and silently dropping
    one of two conflicting knobs leaves an operator reading a count that never applied."""
    with pytest.raises(ValueError, match="m_membranes"):
        NGConfig(membrane_fold="recursive", m_membranes=3)
    with pytest.raises(ValueError, match="m_membranes"):
        NGConfig(m_membranes=3)                               # the default is the recursion
    NGConfig(membrane_fold="flat", m_membranes=3)             # fine: that is the flat knob


def test_an_unknown_fold_is_rejected_not_defaulted():
    with pytest.raises(ValueError, match="membrane_fold"):
        NGConfig(membrane_fold="hierarchical")
    with pytest.raises(ValueError, match="membrane_fold"):
        NGConfig(membrane_fold="")


def test_the_recursion_guards_are_validated():
    with pytest.raises(ValueError, match="membrane_min_cluster"):
        NGConfig(membrane_fold="recursive", membrane_min_cluster=0)
    with pytest.raises(ValueError, match="membrane_max_depth"):
        NGConfig(membrane_fold="recursive", membrane_max_depth=-1)


def test_max_depth_zero_yields_one_partition():
    """The runaway guard at its floor: no split may happen at all, and the result must still be a
    coherent MembraneSet rather than an empty or half-built one."""
    st, _ = _fold(membrane_fold="recursive", membrane_max_depth=0)
    assert st.summary()["membrane_depth"] == 0
    assert st.summary()["membranes"] == 1
    assert st.summary()["engrams_living"] == 1
    mb = st.mset.membranes[0]
    assert {nid for nid, lab in st.label_of.items() if lab == mb.index} == set(mb.member_ids)


def test_a_floor_above_the_population_never_splits():
    st, _ = _fold(membrane_fold="recursive", membrane_min_cluster=200)
    assert st.summary()["membrane_depth"] == 0
    assert st.summary()["membranes"] == 1


def test_a_new_job_with_partial_config_uses_the_current_default():
    from cognition.ng_engine.application import run_job
    from cognition.ng_engine.persistence import _node_to_dict
    nodes, _, t = _corpus()
    result = run_job({"exp_nodes": [_record(n) for n in nodes],
                      "activations": [], "t_now": t.isoformat(),
                      "cfg": {"k": 5}, "embedder": {"kind": "passthrough"}})
    assert result["summary"]["membrane_fold"] == "recursive"
    assert result["summary"]["membrane_depth"] > 0


@pytest.mark.parametrize("mode", ["flat", "recursive"])
def test_a_resumed_job_with_partial_config_keeps_the_snapshot_mode(mode):
    """An omitted mode inherits the snapshot's mode on continuation, not today's default."""
    from cognition.ng_engine.application import run_job
    from cognition.ng_engine.persistence import _node_to_dict
    nodes, _gt, _t = _corpus()
    first, second = nodes[:60], nodes[60:]
    st = replay(first, [], first[-1].timestamp, NGConfig(membrane_fold=mode))
    result = run_job({"exp_nodes": [_record(n) for n in second],
                      "activations": [], "t_now": second[-1].timestamp.isoformat(),
                      "cfg": {"k": 5}, "prev_snapshot": snapshot(st),
                      "embedder": {"kind": "passthrough"},
                      "embedding_source": embedding_source_from(st)})

    assert result["summary"]["membrane_fold"] == mode
    on = restore(result["snapshot"], embedding_source=embedding_source_from(st, second))
    assert on.cfg.membrane_fold == mode
    for mb in on.mset.membranes:
        assert {nid for nid, lab in on.label_of.items() if lab == mb.index} == set(mb.member_ids)


@pytest.mark.parametrize("legacy", [False, True])
def test_a_flat_count_is_validated_after_inheriting_the_snapshot_mode(legacy):
    from cognition.ng_engine.application import run_job
    flat, _ = _fold(membrane_fold="flat", m_membranes=3)
    saved = snapshot(flat)
    if legacy:
        del saved["cfg"]["membrane_fold"]
        saved["digest"] = digest(saved)
    cfg = {"k": 5, "m_membranes": 3}
    result = run_job({"exp_nodes": [], "activations": [], "t_now": flat.t_last.isoformat(),
                      "cfg": cfg, "prev_snapshot": saved,
                      "embedder": {"kind": "passthrough"},
                      "embedding_source": embedding_source_from(flat)})
    assert "membrane_fold" not in cfg, "job configuration must not be mutated"
    assert result["summary"]["membrane_fold"] == "flat"
    assert result["summary"]["membranes"] == 3
    on = restore(result["snapshot"], embedding_source=embedding_source_from(flat))
    for membrane in on.mset.membranes:
        assert set(membrane.member_ids) == {
            nid for nid, label in on.label_of.items() if label == membrane.index}
