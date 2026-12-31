"""End-to-end tests for cognition/ng_engine/pipeline.py — the replayable engram-dynamics loop.

Everything here is synthetic (planted membranes with known ground truth; ExpNodes carry
their own embeddings), deterministic (fixed seeds, explicit timestamps, no wall clock),
and SMALL (2 membranes x 5 nodes, 30-60 day spans) so each test runs in seconds.

For dim=24, spread=0.18, seed=11 and min_semantic=0.3, expect
within-membrane cosine ~ 0.5-0.65 (sparks), cross-membrane ~ 0 (no
spurious bonds), near-duplicate cosine ~ 0.996 (droplets).
"""
from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import pytest

from cognition.ng_engine.contract import EMBEDDING_DTYPE, Activation
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.synthetic import (T0, duplicate_of, novel_in_membrane, planted_nodes,
                                       reheat_schedule)

# Individual tests override bond_half_life_days
# to speed up or slow down the forgetting clock.
# membrane_fold="flat": the fold is not this suite's subject and these fixtures sit below the
# recursive floor (2 * membrane_min_cluster = 8 admitted, bonded nodes), where the recursion
# declines to split and every planted pair collapses to ONE membrane.
CFG = dict(k=3, min_semantic=0.3, bond_half_life_days=30.0, phi_break=0.15,
           heat_half_life_days=21.0, consolidate_every_days=7.0, membrane_fold="flat")


def cfg(**over) -> NGConfig:
    return NGConfig(**{**CFG, **over})


def base_nodes():
    """2 planted membranes x 5 exp-nodes, arrivals 2h apart from T0 (fresh objects)."""
    return planted_nodes(n_membranes=2, per_membrane=5, dim=24, spread=0.18, seed=11)


def rich_scenario():
    """The full-featured stream: 10 planted arrivals + 1 droplet + 1 spark; weekly reheats
    of an m0 pair + one activation containing an orphan id. Rebuilt fresh on every call so
    replay runs never share mutable objects."""
    nodes, gt = base_nodes()
    extra = [duplicate_of(nodes[0], "dup-a0", T0 + timedelta(days=10)),
             novel_in_membrane(nodes, 0, gt, "nova", T0 + timedelta(days=12), seed=9)]
    a_ids = [n.node_id for n in nodes if gt[n.node_id] == 0]
    acts = reheat_schedule(a_ids[:2], T0 + timedelta(days=3), every_days=7.0, count=5,
                           weight=1.5)
    acts.append(Activation(timestamp=T0 + timedelta(days=8), node_ids=["ghost-1", "m1n00"]))
    return nodes + extra, acts


# --------------------------------------------------------------------------- determinism

def test_determinism_identical_chronicle_and_summary():
    """replay is a pure function of (content, activation history, t_now): two runs over
    independently rebuilt but identical inputs produce byte-identical chronicle JSON and
    an identical summary dict."""
    t_end = T0 + timedelta(days=40)
    n1, a1 = rich_scenario()
    n2, a2 = rich_scenario()
    s1 = replay(n1, a1, t_end, cfg())
    s2 = replay(n2, a2, t_end, cfg())
    assert s1.chronicle.to_json() == s2.chronicle.to_json()
    assert s1.summary() == s2.summary()
    assert s1.ids == s2.ids
    assert np.array_equal(s1.heat.h, s2.heat.h)


def test_replay_prefix_consistency():
    """replay(full streams, t1) == replay(streams truncated at t1, t1): the state as of t1
    depends only on events <= t1, so pre-truncating the log changes nothing (chronicle-
    identical, not merely summary-identical)."""
    t1 = T0 + timedelta(days=20)
    n_full, a_full = rich_scenario()
    s_full = replay(n_full, a_full, t1, cfg())
    n_tr, a_tr = rich_scenario()
    s_trunc = replay([n for n in n_tr if n.timestamp <= t1],
                     [a for a in a_tr if a.timestamp <= t1], t1, cfg())
    assert s_full.chronicle.to_json() == s_trunc.chronicle.to_json()
    assert s_full.summary() == s_trunc.summary()
    assert s_full.ids == s_trunc.ids
    assert np.array_equal(s_full.heat.h, s_trunc.heat.h)


def test_replay_guard_future_activations_have_no_effect():
    """Activations dated AFTER t_now are excluded, never clamped: adding heavy future
    recalls to the log leaves the state as of t_now bit-identical (heat, ids, bond
    plasticity, chronicle)."""
    t_end = T0 + timedelta(days=40)
    n1, a1 = rich_scenario()
    future = [Activation(timestamp=t_end + timedelta(days=d),
                         node_ids=["m0n00", "m0n01"], weight=5.0) for d in (1, 3, 10)]
    s_with = replay(n1, a1 + future, t_end, cfg())
    n2, a2 = rich_scenario()
    s_without = replay(n2, a2, t_end, cfg())
    assert s_with.chronicle.to_json() == s_without.chronicle.to_json()
    assert s_with.summary() == s_without.summary()
    assert s_with.ids == s_without.ids
    assert np.array_equal(s_with.heat.h, s_without.heat.h)
    phis_with = {k: b.phi for k, b in s_with.bonds.bonds.items()}
    phis_without = {k: b.phi for k, b in s_without.bonds.bonds.items()}
    assert phis_with == phis_without


# --------------------------------------------------------------------- empty activation log

def test_empty_log_membranes_form_and_phi_decays_purely():
    """With NO activations, structure still self-organizes from arrivals alone (>= 2
    membranes over the planted pair), while every bond's plasticity only DECAYS from its
    birth value 1.0 (Hebbian reinforcement fires exclusively on activation events) and no
    heat events are chronicled."""
    nodes, _ = base_nodes()
    state = replay(nodes, [], T0 + timedelta(days=30), cfg())
    assert state.chronicle.by_stage("heat") == []
    assert state.mset is not None and len(state.mset.membranes) >= 2
    assert len(state.bonds) > 0
    for b in state.bonds.bonds.values():
        assert b.reinforcements == 0
        assert b.last_reinforced_t is None
        assert 0.0 < b.phi < 1.0        # pure exponential decay from phi=1.0 at birth


def test_no_events_at_all_yields_empty_consolidated_state():
    """The degenerate reduction: an empty event window returns an empty but well-formed
    state stamped with t_now."""
    t_now = T0 + timedelta(days=5)
    state = replay([], [], t_now, cfg())
    assert state.n_active == 0
    assert state.t_last == t_now
    assert state.chronicle.entries == []
    assert state.summary()["active_nodes"] == 0


# ------------------------------------------------------------------- founder/droplet/spark

def test_founder_droplet_spark_gate():
    """The novelty gate's three verdicts on planted ground truth: the first arrival is a
    FOUNDER (nu=1); a near-duplicate (cosine ~ 0.996) is a DROPLET — aliased to its
    original, NOT admitted, injecting exactly droplet_heat locally; a genuinely novel
    in-membrane node is a SPARK — admitted and bonded only at semantic >= min_semantic."""
    nodes, gt = base_nodes()
    t_dup = T0 + timedelta(days=10)
    dup = duplicate_of(nodes[0], "dup-a0", t_dup)
    nova = novel_in_membrane(nodes, 0, gt, "nova", T0 + timedelta(days=12), seed=9)
    state = replay(nodes + [dup, nova], [], T0 + timedelta(days=20), cfg())

    novelty = {p.node_id: p for p in state.chronicle.by_stage("novelty")}
    # FOUNDER: the very first arrival, unconditionally admitted.
    first = state.chronicle.by_stage("novelty")[0]
    assert first.node_id == "m0n00"
    assert first.decision == "founder"
    assert first.novelty == 1.0
    assert "m0n00" in state.ids

    # DROPLET: alias set, no active node added, no embedding row for it.
    assert novelty["dup-a0"].decision == "droplet"
    assert state.alias["dup-a0"] == "m0n00"
    assert "dup-a0" not in state.ids
    assert "dup-a0" not in state.nodes
    assert "dup-a0" in state.merged
    assert novelty["dup-a0"].heat_injected == pytest.approx(state.cfg.droplet_heat)

    # SPARK: admitted as an active node, bonds wired respecting min_semantic.
    assert novelty["nova"].decision == "spark"
    assert novelty["nova"].novelty >= state.cfg.novelty_tau
    assert "nova" in state.ids and "nova" in state.nodes
    nova_bonds = [b for k, b in state.bonds.bonds.items() if "nova" in k]
    assert len(nova_bonds) >= 1
    for b in state.bonds.bonds.values():        # min_semantic holds graph-wide
        assert b.semantic >= state.cfg.min_semantic


def test_droplet_injects_exactly_droplet_heat_at_target():
    """Heat accounting of a droplet, isolated by a paired run: replaying WITH the duplicate
    vs WITHOUT it (t_now = the droplet's arrival instant, so no decay follows) leaves the
    target node's heat higher by exactly cfg.droplet_heat and adds no active node."""
    t_dup = T0 + timedelta(days=10)
    n1, _ = base_nodes()
    with_dup = replay(n1 + [duplicate_of(n1[0], "dup-a0", t_dup)], [], t_dup, cfg())
    n2, _ = base_nodes()
    without = replay(n2, [], t_dup, cfg())
    diff = with_dup.heat_by_id()["m0n00"] - without.heat_by_id()["m0n00"]
    assert diff == pytest.approx(with_dup.cfg.droplet_heat, abs=1e-9)
    assert with_dup.n_active == without.n_active


# ----------------------------------------------------------------------------- rebirth

def test_rebirth_readmits_cold_node_on_recall():
    """Forgetting is inaccessibility, not destruction: with a short bond half-life
    (10 days) and no recalls, every bond decays below phi_break by the day-35 sweep and
    all nodes detach to cold storage; a later activation referencing two cold nodes
    REBIRTHS them — re-admitted, re-bonded to each other through the graveyard
    (evidence-driven force re-wiring), listed in HeatEventProfile.reborn, and still active
    after the final consolidation."""
    nodes, _ = base_nodes()
    act = Activation(timestamp=T0 + timedelta(days=37), node_ids=["m1n00", "m1n01"],
                     weight=1.0)
    state = replay(nodes, [act], T0 + timedelta(days=40),
                   cfg(bond_half_life_days=10.0))

    # the pair's bond previously BROKE from neglect (so rebirth crossed the graveyard)
    broken_pairs = {(b["a_id"], b["b_id"])
                    for p in state.chronicle.by_stage("forgetting")
                    for b in p.bonds_broken}
    assert ("m1n00", "m1n01") in broken_pairs

    heat_profiles = state.chronicle.by_stage("heat")
    assert len(heat_profiles) == 1
    assert heat_profiles[0].reborn == ["m1n00", "m1n01"]
    assert sorted(heat_profiles[0].injected) == ["m1n00", "m1n01"]

    # reborn nodes are active again; their mutual bond was force-re-wired
    assert "m1n00" in state.nodes and "m1n01" in state.nodes
    assert ("m1n00", "m1n01") in state.bonds.bonds
    assert "m1n00" not in state.cold and "m1n01" not in state.cold
    # the never-recalled rest of the engram space stayed cold
    assert "m0n00" in state.cold


# ------------------------------------------------------------------------ forgetting arc

def forgetting_arc_state():
    """Membrane m0 reheated weekly for 9 weeks; membrane m1 never recalled; 60-day span
    with bond half-life 10 days (bonds break from neglect around day 28-42)."""
    nodes, gt = base_nodes()
    a_ids = [n.node_id for n in nodes if gt[n.node_id] == 0]
    acts = reheat_schedule(a_ids[:2], T0 + timedelta(days=3), every_days=7.0, count=9,
                           weight=1.5)
    return replay(nodes, acts, T0 + timedelta(days=60), cfg(bond_half_life_days=10.0))


def _majority_prefix(engram, prefix):
    return sum(1 for i in engram.member_ids if i.startswith(prefix)) > len(engram.member_ids) / 2


def test_forgetting_arc_neglected_membrane_dies_reheated_survives():
    """The consolidation-resists-forgetting coupling: over the same 60 days, the neglected
    membrane completes the full arc (bonds break -> its nodes detach to cold storage -> its
    engram's status flips to 'forgotten'), while the weekly-reheated membrane's engram
    survives because Hebbian reinforcement outpaces plasticity decay."""
    state = forgetting_arc_state()

    # bonds broke, then (no later than the detach epoch) nodes detached
    fprofiles = state.chronicle.by_stage("forgetting")
    m1_break_epochs = [i for i, p in enumerate(fprofiles)
                       if any(b["a_id"].startswith("m1") and b["b_id"].startswith("m1")
                              for b in p.bonds_broken)]
    m1_detach_epochs = [i for i, p in enumerate(fprofiles)
                        if any(n.startswith("m1") for n in p.nodes_detached)]
    assert m1_break_epochs, "neglected membrane's bonds never broke"
    assert m1_detach_epochs, "neglected membrane's nodes never detached"
    assert min(m1_break_epochs) <= min(m1_detach_epochs)

    # cold storage grew with exactly the neglected members; no m1 node remains active
    assert len(state.cold) >= 3
    assert all(not i.startswith("m1") for i in state.ids)
    assert all(i.startswith("m1") for i in state.cold.nodes)

    # engram verdicts: neglected forgotten, reheated alive
    m1_engrams = [e for e in state.engrams() if _majority_prefix(e, "m1")]
    m0_engrams = [e for e in state.engrams() if _majority_prefix(e, "m0")]
    assert m1_engrams and all(e.status == "forgotten" for e in m1_engrams)
    assert m0_engrams and any(e.status != "forgotten" for e in m0_engrams)


def test_state_surgery_consistency_after_detachments():
    """After detachment surgery the parallel state arrays stay aligned: ids, heat vector,
    embedding rows, and labels have one entry per active node; the node map carries no
    stale ids; active and cold sets are disjoint; every surviving bond joins active ids."""
    state = forgetting_arc_state()
    assert len(state.cold) > 0                                  # surgery actually happened
    n = state.n_active
    assert len(state.ids) == n == len(set(state.ids))
    assert state.heat.h.shape == (n,)
    assert state.emb is not None and state.emb.shape[0] == n
    assert state.labels_array().shape == (n,)
    assert set(state.nodes.keys()) == set(state.ids)
    assert set(state.ids).isdisjoint(set(state.cold.nodes))
    assert set(state.label_of.keys()) <= set(state.ids)
    for a_id, b_id in state.bonds.bonds:
        assert a_id in state.nodes and b_id in state.nodes


# ------------------------------------------------------------------------- consolidation

def test_consolidation_reheated_bond_outconsolidates_neglected_bond():
    """Hebbian consolidation is selective: after 30 days, the weekly co-recalled pair's
    bond has strictly greater plasticity than every same-age bond inside the never-recalled
    membrane (both cohorts were born in the same arrival/refresh window and share the same
    decay clock, so the gap is pure reinforcement)."""
    nodes, _ = base_nodes()
    acts = reheat_schedule(["m0n00", "m0n01"], T0 + timedelta(days=3), every_days=7.0,
                           count=5, weight=1.5)
    state = replay(nodes, acts, T0 + timedelta(days=30), cfg())
    reheated = state.bonds.bonds[("m0n00", "m0n01")]
    # recalls at days 3/10/17/24 fall inside the 30-day window (day 31 is beyond t_now)
    assert reheated.reinforcements == 4
    neglected = [b for (a, b_), b in state.bonds.bonds.items()
                 if a.startswith("m1") and b_.startswith("m1")]
    assert neglected, "planted m1 membrane produced no internal bonds"
    for b in neglected:
        assert reheated.phi > b.phi


def test_homeostasis_phi_never_exceeds_cap():
    """Bounded Hebbian: under a barrage of heavy daily co-recalls (weight 3, 26 events)
    plasticity saturates AT the homeostatic cap phi_max — reached exactly (t_now coincides
    with the last recall, so no decay follows) and never exceeded on any bond."""
    nodes, _ = base_nodes()
    acts = reheat_schedule(["m0n00", "m0n01", "m0n02"], T0 + timedelta(days=2),
                           every_days=1.0, count=26, weight=3.0)
    t_end = acts[-1].timestamp                       # last recall == t_now: no decay after
    state = replay(nodes, acts, t_end, cfg())
    phis = [b.phi for b in state.bonds.bonds.values()]
    assert max(phis) <= state.cfg.phi_max + 1e-12
    assert max(phis) == pytest.approx(state.cfg.phi_max)        # the cap actually binds


# ---------------------------------------------------------------- chronicle completeness

def test_chronicle_completeness():
    """The chronicle is a total account: one novelty profile per arrival, one heat profile
    per activation, one consolidation AND one forgetting profile per epoch; every entry
    renders a non-empty describe(); the whole thing serializes to valid JSON."""
    t_end = T0 + timedelta(days=40)
    nodes, acts = rich_scenario()
    state = replay(nodes, acts, t_end, cfg())

    novelty = state.chronicle.by_stage("novelty")
    assert len(novelty) == len(nodes) == 12
    assert [p.node_id for p in novelty] == [n.node_id for n in sorted(nodes, key=lambda n: n.timestamp)]
    assert all(p.decision in ("founder", "droplet", "spark") for p in novelty)

    assert len(state.chronicle.by_stage("heat")) == len(acts) == 6
    assert state.epochs > 0
    assert len(state.chronicle.by_stage("consolidation")) == state.epochs
    assert len(state.chronicle.by_stage("forgetting")) == state.epochs

    for entry in state.chronicle.entries:
        text = entry.describe()
        assert isinstance(text, str) and text.strip()

    parsed = json.loads(state.chronicle.to_json())
    assert len(parsed) == len(state.chronicle.entries)


# ------------------------------------------------------------------------- config & edge

def test_config_validation_rejects_bad_values():
    """The config fails loudly at construction: non-positive phi_max, non-positive
    consolidation cadence, a novelty threshold outside [0, 1] and an unknown admission gate
    all raise ValueError.
    Unknown gates must never silently fall through to the cosine implementation."""
    with pytest.raises(ValueError):
        NGConfig(phi_max=0.0)
    with pytest.raises(ValueError):
        NGConfig(phi_max=-1.0)
    with pytest.raises(ValueError):
        NGConfig(consolidate_every_days=0.0)
    with pytest.raises(ValueError):
        NGConfig(consolidate_every_days=-7.0)
    with pytest.raises(ValueError):
        NGConfig(novelty_tau=-0.01)
    with pytest.raises(ValueError):
        NGConfig(novelty_tau=1.01)
    with pytest.raises(ValueError):
        NGConfig(admission_gate="bogus")


def test_orphan_activation_ids_reported_not_fatal():
    """An activation referencing an id that resolves to nothing (never seen, not cold) is
    reported verbatim in HeatEventProfile.orphaned; the known id in the same event still
    receives its heat and the run completes normally."""
    nodes, _ = base_nodes()
    act = Activation(timestamp=T0 + timedelta(days=5), node_ids=["ghost-1", "m0n00"],
                     weight=1.0)
    state = replay(nodes, [act], T0 + timedelta(days=10), cfg())
    profile = state.chronicle.by_stage("heat")[0]
    assert profile.orphaned == ["ghost-1"]
    assert profile.injected.get("m0n00") == pytest.approx(1.0)
    assert state.summary()["active_nodes"] == state.n_active > 0

    # an activation whose ids are ALL orphans is also non-fatal and reinforces nothing
    n2, _ = base_nodes()
    all_orphan = Activation(timestamp=T0 + timedelta(days=5), node_ids=["ghost-a", "ghost-b"])
    s2 = replay(n2, [all_orphan], T0 + timedelta(days=10), cfg())
    p2 = s2.chronicle.by_stage("heat")[0]
    assert p2.orphaned == ["ghost-a", "ghost-b"]
    assert p2.injected == {}
    assert all(b.reinforcements == 0 for b in s2.bonds.bonds.values())


# --------------------------------------------------------- the active embedding matrix
# `NGState.emb` is backed by a capacity-doubling buffer and exposed as a view, because the
# previous `np.vstack([state.emb, emb])` per admission copied the whole matrix every time.
# These pin the semantics every reader depends on: a view of exactly the used rows, byte-equal
# to what vstack produced, correct across a growth reallocation, and assignable.

def _state(dim=8):
    from cognition.ng_engine.pipeline import NGState
    return NGState(NGConfig())


def test_emb_is_none_until_a_row_is_appended():
    st = _state()
    assert st.emb is None
    st.emb_append(np.ones(4) / 2.0)
    assert st.emb is not None and st.emb.shape == (1, 4)


def test_emb_append_matches_vstack_exactly_across_a_growth_reallocation():
    """The buffer starts at 16 rows and doubles; 40 appends cross two boundaries."""
    rng = np.random.default_rng(7)
    rows = rng.normal(size=(40, 6))
    rows = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(EMBEDDING_DTYPE)
    st = _state()
    ref = None
    for i, r in enumerate(rows):
        st.emb_append(r)
        ref = r[None, :] if ref is None else np.vstack([ref, r])
        assert st.emb.shape == (i + 1, 6), f"wrong shape after {i+1} appends"
        assert st.emb.dtype == EMBEDDING_DTYPE
        assert np.array_equal(st.emb, ref), f"diverged from vstack at row {i}"


def test_emb_exposes_a_view_of_only_the_used_rows():
    st = _state()
    for i in range(3):
        st.emb_append(np.eye(5)[i])
    v = st.emb
    assert v.shape == (3, 5)                      # not the 16-row buffer
    assert v.base is not None                     # a view, not a copy
    assert np.array_equal(v @ np.eye(5)[1], [0.0, 1.0, 0.0])


def test_rows_taken_before_a_growth_keep_their_values():
    """`agents.py` and the dedup path hold per-row references while admission continues.
    A reallocation abandons the old buffer rather than mutating it, so those stay valid."""
    st = _state()
    first = (np.arange(4, dtype=float) / 10.0).astype(EMBEDDING_DTYPE)
    st.emb_append(first)
    held = st.emb[0]                              # a view into the ORIGINAL buffer
    for i in range(40):                           # force at least two reallocations
        st.emb_append(np.full(4, i + 1.0))
    assert np.array_equal(held, first), "a row reference went stale across a growth"
    assert np.array_equal(st.emb[0], first)


def test_emb_setter_accepts_a_matrix_a_single_row_and_none():
    st = _state()
    m = np.arange(12, dtype=float).reshape(3, 4)
    st.emb = m                                    # snapshot restore does this
    assert np.array_equal(st.emb, m)
    st.emb_append(np.full(4, 99.0))               # appending after a restore must still work
    assert st.emb.shape == (4, 4) and np.array_equal(st.emb[3], np.full(4, 99.0))
    st.emb = m[0]                                 # a bare 1-D row is promoted to (1, d)
    assert st.emb.shape == (1, 4)
    st.emb = None
    assert st.emb is None


def test_emb_survives_the_detach_compaction():
    """Detachment does `state.emb = state.emb[keep]` — fancy-indexing a view, then reassigning."""
    st = _state()
    for i in range(5):
        st.emb_append(np.eye(5)[i])
    keep = [0, 2, 4]
    st.emb = st.emb[keep]
    assert st.emb.shape == (3, 5)
    assert np.array_equal(st.emb, np.eye(5)[keep])
    st.emb_append(np.full(5, 7.0))                # and keeps growing from the compacted state
    assert st.emb.shape == (4, 5)


# ------------------------------------------------------------------- the labels cache
# `labels_array` is cached and extended rather than rebuilt, because every arrival asks for it.
# Labels are only assigned at consolidation, so the risk is serving a STALE label after any
# mutation of `label_of` or `ids`.

def _ref_labels(st):
    return np.array([st.label_of.get(i, -1) for i in st.ids], dtype=np.int64)


def test_labels_array_extends_with_minus_one_for_newly_admitted_nodes():
    st = _state()
    st.ids = ["a", "b"]
    st.label_of = {"a": 0, "b": 1}
    st._lab_dirty = True
    assert np.array_equal(st.labels_array(), [0, 1])
    st.ids.append("c")                                # admitted, not yet through a membrane pass
    assert np.array_equal(st.labels_array(), [0, 1, -1])
    assert np.array_equal(st.labels_array(), _ref_labels(st))


def test_labels_array_reflects_a_reassignment_at_the_same_length():
    """Consolidation relabels ids that already exist — the length does not change, so only the
    dirty flag can catch it."""
    st = _state()
    st.ids = ["a", "b", "c"]
    st.label_of = {"a": 0, "b": 0, "c": 0}
    st._lab_dirty = True
    assert np.array_equal(st.labels_array(), [0, 0, 0])
    st.label_of = {"a": 1, "b": 2, "c": 3}
    st._lab_dirty = True                              # what _consolidate sets
    assert np.array_equal(st.labels_array(), [1, 2, 3])


def test_labels_array_survives_a_compaction_that_shortens_ids():
    st = _state()
    st.ids = ["a", "b", "c", "d"]
    st.label_of = {"a": 0, "b": 1, "c": 2, "d": 3}
    st._lab_dirty = True
    assert np.array_equal(st.labels_array(), [0, 1, 2, 3])
    st.ids = ["a", "c"]                               # detach compaction: positions shift
    st.label_of.pop("b", None); st.label_of.pop("d", None)
    st._lab_dirty = True
    assert np.array_equal(st.labels_array(), [0, 2])
    assert np.array_equal(st.labels_array(), _ref_labels(st))


def test_labels_array_grows_past_its_initial_capacity():
    st = _state()
    st.ids = ["n0"]
    st.label_of = {"n0": 5}
    st._lab_dirty = True
    assert np.array_equal(st.labels_array(), [5])
    for i in range(1, 40):                            # crosses the 16-row start and a doubling
        st.ids.append(f"n{i}")
        st.label_of[f"n{i}"] = i
        assert np.array_equal(st.labels_array(), _ref_labels(st)), f"diverged at {i} ids"


def test_labels_array_returns_only_the_used_prefix():
    st = _state()
    st.ids = ["a", "b"]
    st.label_of = {"a": 7, "b": 8}
    st._lab_dirty = True
    assert st.labels_array().shape == (2,)


@pytest.mark.parametrize("changed", ["text", "timestamp", "frame"])
@pytest.mark.parametrize("gate", ["cosine", "srit"])
def test_distinct_observations_survive_identical_embeddings(changed, gate):
    from cognition.ng_engine.contract import ExpNode
    first = ExpNode("a", "Staging target is zone-A", T0, embedding=[1, 0],
                    frame={"polarity": "positive"})
    second = ExpNode("b", first.text, T0, embedding=[1, 0], frame=first.frame.copy())
    if changed == "text":
        second.text = "Staging target is zone-B"
    elif changed == "timestamp":
        second.timestamp += timedelta(seconds=1)
    else:
        second.frame = {"polarity": "negative"}
    state = replay([first, second], [], T0 + timedelta(minutes=1),
                   cfg(preserve_distinct_observations=True, admission_gate=gate))
    assert set(state.ids) == {"a", "b"}
    assert state.alias == {}
    assert state.mset is not None and len(state.mset.membranes) == 1
    assert state.chronicle.by_stage("novelty")[-1].decision == "spark"


def test_equivalent_observation_still_merges_with_provenance():
    from cognition.ng_engine.contract import ExpNode
    nodes = [ExpNode(n, "Staging target is zone-A", T0, embedding=[1, 0]) for n in ("a", "b")]
    state = replay(nodes, [], T0, cfg(preserve_distinct_observations=True))
    assert state.ids == ["a"]
    assert state.alias == {"b": "a"}
    assert state.merged["b"].text == nodes[1].text


@pytest.mark.parametrize("gate", ["cosine", "srit"])
def test_preserved_reexperience_still_rewarms_the_existing_node(gate):
    from cognition.ng_engine.contract import ExpNode
    def observation(id, day):
        return ExpNode(id, "Buses run from the station", T0 + timedelta(days=day), embedding=[1, 0])
    config = cfg(preserve_distinct_observations=True, admission_gate=gate,
                 heat_half_life_days=1, diffusion_rate=0)
    # Eight half-lives would otherwise leave only the founder's decayed initial heat.
    nodes = [observation("original", 0)] + [observation(f"repeat-{day}", day) for day in range(1, 9)]
    state = replay(nodes, [], nodes[-1].timestamp, config)
    without_last = replay(nodes[:-1], [], nodes[-1].timestamp, config)
    assert state.heat_by_id()["original"] - without_last.heat_by_id()["original"] == pytest.approx(config.droplet_heat)
    assert state.heat_by_id()["original"] >= config.droplet_heat
    assert set(state.ids) == {n.node_id for n in nodes}
    assert not state.alias
    assert state.chronicle.by_stage("novelty")[-1].heat_injected >= config.droplet_heat
