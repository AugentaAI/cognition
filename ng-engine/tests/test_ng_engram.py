"""Tests for cognition/ng_engine/engram.py — the engram ledger with lineage identity.

Everything here builds Membrane/MembraneSet objects directly (plus one integration test
via form_membranes on a tiny planted two-block graph). Deterministic: fixed timestamps,
no randomness, no network.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest
import scipy.sparse as sp

from cognition.ng_engine.contract import iso
from cognition.ng_engine.engram import WEAKENED_FRACTION, EngramLedger, _jaccard, _majority_class
from cognition.ng_engine.membrane import Membrane, MembraneSet, form_membranes, membrane_strength


# --------------------------------------------------------------------------- helpers
def T(day: int) -> datetime:
    """Fixed, explicit UTC timestamps — one per consolidation epoch."""
    return datetime(2026, 1, day, 12, 0, 0, tzinfo=timezone.utc)


def mk_membrane(index: int, member_ids, permeability: float = 0.1,
                core_id: str | None = None) -> Membrane:
    ids = list(member_ids)
    return Membrane(index=index, member_ids=ids,
                    memberships={i: 1.0 for i in ids},
                    permeability=permeability,
                    core_id=core_id if core_id is not None else ids[0])


def mk_mset(membranes) -> MembraneSet:
    ids = sorted({i for m in membranes for i in m.member_ids})
    labels = np.full(len(ids), -1, dtype=int)
    for m in membranes:
        for nid in m.member_ids:
            labels[ids.index(nid)] = m.index
    return MembraneSet(ids=ids, labels=labels, membranes=list(membranes),
                       eigenvalues=np.zeros(0))


EMPTY_MSET = MembraneSet(ids=[], labels=np.zeros(0, dtype=int), membranes=[],
                         eigenvalues=np.zeros(0))


# --------------------------------------------------------------------------- BORN
def test_born_first_reconcile_mints_sequential_ids_with_born_changelog():
    """First reconcile: every eligible membrane births exactly one engram, ids are minted
    sequentially e001, e002, ... in membrane list order, each with one 'born' changelog
    entry recording 0 -> size members."""
    led = EngramLedger()
    mset = mk_mset([mk_membrane(0, ["a", "b", "c"]), mk_membrane(1, ["d", "e"])])
    matched, events = led.reconcile(mset, T(1))

    assert matched == {0: "e001", 1: "e002"}
    assert sorted(led.engrams) == ["e001", "e002"]
    assert [ev.kind for ev in events] == ["born", "born"]
    e1 = led.get("e001")
    assert e1.status == "active"
    assert e1.member_ids == ["a", "b", "c"]
    assert e1.born_t == T(1)
    assert len(e1.changelog) == 1
    assert e1.changelog[0].kind == "born"
    assert e1.changelog[0].members_before == 0
    assert e1.changelog[0].members_after == 3
    assert e1.changelog[0].t == iso(T(1))


def test_born_copies_membrane_geometry_strength_and_core():
    """Birth copies the membrane's permeability/strength/core verbatim; peak strength is
    initialised to the birth strength; heat and summary come from the optional maps."""
    led = EngramLedger()
    perm = 0.2
    mset = mk_mset([mk_membrane(0, ["a", "b", "c"], permeability=perm, core_id="b")])
    led.reconcile(mset, T(1), heat_by_membrane={0: 1.25},
                  text_of_node={"b": "the core verbatim text"})
    e = led.get("e001")
    assert e.core_id == "b"
    assert e.permeability == pytest.approx(perm)
    assert e.strength == pytest.approx(membrane_strength(perm, 3))
    assert e.peak_strength == pytest.approx(e.strength)
    assert e.heat == pytest.approx(1.25)
    assert e.summary == "the core verbatim text"


def test_born_summary_falls_back_to_core_id_without_text_map():
    """Without text_of_node, an engram's extractive summary degrades to the core id."""
    led = EngramLedger()
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b"])]), T(1))
    assert led.get("e001").summary == "a"


def test_membranes_below_min_size_do_not_create_engrams():
    """A membrane with size < min_membrane_size is invisible to the ledger: no engram,
    no mapping entry, no events."""
    led = EngramLedger(min_membrane_size=2)
    mset = mk_mset([mk_membrane(0, ["solo"]), mk_membrane(1, ["a", "b"])])
    matched, events = led.reconcile(mset, T(1))
    assert matched == {1: "e001"}
    assert len(led.engrams) == 1
    assert [ev.kind for ev in events] == ["born"]

    led3 = EngramLedger(min_membrane_size=3)
    matched3, events3 = led3.reconcile(mk_mset([mk_membrane(0, ["a", "b"])]), T(1))
    assert matched3 == {} and events3 == [] and led3.engrams == {}


# --------------------------------------------------------------------------- CONTINUED / EVOLVED
def test_continued_same_members_emits_no_evolved_event():
    """Re-presenting the identical membership continues the engram silently: no lineage
    event, but the strength history still gains one sample per epoch."""
    led = EngramLedger()
    mset = mk_mset([mk_membrane(0, ["a", "b", "c"])])
    led.reconcile(mset, T(1))
    matched, events = led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"])]), T(2))
    assert matched == {0: "e001"}
    assert events == []
    e = led.get("e001")
    assert len(e.changelog) == 1                      # only the birth
    assert len(e.strength_history) == 2               # sampled every epoch regardless


def test_evolved_keeps_lineage_id_and_logs_gained_lost():
    """Identity is a lineage anchor, NOT a content hash: when membership changes but
    Jaccard >= threshold, the SAME engram_id survives, an 'evolved' event records the
    exact gained/lost member ids, and no new engram is minted."""
    led = EngramLedger(jaccard_match=0.3)
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"])]), T(1))
    # {a,b,c} vs {a,b,d}: Jaccard = 2/4 = 0.5 >= 0.3 → same lineage
    matched, events = led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "d"])]), T(2))
    assert matched == {0: "e001"}
    assert sorted(led.engrams) == ["e001"]            # no birth: id survived the change
    assert [ev.kind for ev in events] == ["evolved"]
    ev = events[0]
    assert "gained d" in ev.detail
    assert "lost c" in ev.detail
    assert ev.members_before == 3 and ev.members_after == 3
    e = led.get("e001")
    assert e.member_ids == ["a", "b", "d"]
    assert e.status == "active"


def test_id_stable_across_many_epochs_of_drift():
    """The lineage anchor survives gradual total turnover: three epochs of one-member
    drift keep engram e001 alive even though the final membership shares only one member
    with birth — a content hash would have minted three ids."""
    led = EngramLedger(jaccard_match=0.3)
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"])]), T(1))
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "d"])]), T(2))
    led.reconcile(mk_mset([mk_membrane(0, ["a", "d", "e"])]), T(3))
    assert sorted(led.engrams) == ["e001"]
    assert led.get("e001").member_ids == ["a", "d", "e"]
    kinds = [ev.kind for ev in led.get("e001").changelog]
    assert kinds == ["born", "evolved", "evolved"]


def test_continuation_updates_strength_peak_heat_core_and_summary():
    """A matched engram absorbs the membrane's current state: strength tracks the
    membrane, peak_strength is a running max, heat/core/summary refresh each epoch."""
    led = EngramLedger()
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"], permeability=0.1)]), T(1))
    s1 = membrane_strength(0.1, 3)
    # weaker wall next epoch: strength drops (but not below the weakened line)
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"], permeability=0.2, core_id="c")]),
                  T(2), heat_by_membrane={0: 0.7}, text_of_node={"c": "new core text"})
    e = led.get("e001")
    s2 = membrane_strength(0.2, 3)
    assert s2 < s1
    assert e.strength == pytest.approx(s2)
    assert e.peak_strength == pytest.approx(s1)       # running max retained
    assert e.heat == pytest.approx(0.7)
    assert e.core_id == "c"
    assert e.summary == "new core text"


def test_below_threshold_overlap_is_a_death_plus_unrelated_birth():
    """When overlap falls below jaccard_match the lineage genuinely breaks: the old
    engram is forgotten and the new membrane births a NEW id."""
    led = EngramLedger(jaccard_match=0.3)
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c", "d", "e"])]), T(1))
    # {a} overlap of 1/9 ≈ 0.11 < 0.3 → no match
    matched, events = led.reconcile(
        mk_mset([mk_membrane(0, ["a", "v", "w", "x", "y"])]), T(2))
    assert matched == {0: "e002"}
    assert led.get("e001").status == "forgotten"
    assert {ev.kind for ev in events} == {"born", "forgotten"}


# --------------------------------------------------------------------------- FORGOTTEN
def test_forgotten_flips_status_zeroes_strength_and_keeps_record():
    """An engram whose membrane dissolves is FORGOTTEN: status flips, strength drops to
    exactly 0.0, but the record and full changelog are retained (inaccessibility, not
    destruction) and it leaves the living() view."""
    led = EngramLedger()
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"])]), T(1))
    matched, events = led.reconcile(EMPTY_MSET, T(2))
    assert matched == {}
    assert [ev.kind for ev in events] == ["forgotten"]
    e = led.get("e001")
    assert e.status == "forgotten"
    assert e.strength == 0.0
    assert e.member_ids == ["a", "b", "c"]            # record retained
    assert [ev.kind for ev in e.changelog] == ["born", "forgotten"]
    assert e.changelog[-1].members_before == 3 and e.changelog[-1].members_after == 0
    assert led.living() == []
    assert led.get("e001") is e                       # still in the book of engrams


def test_forgotten_engram_never_rematches_reappearance_is_a_new_birth():
    """Matching runs against LIVING engrams only: if the identical membership returns
    after a forgetting, the ledger mints a new id rather than resurrecting the old one."""
    led = EngramLedger()
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"])]), T(1))
    led.reconcile(EMPTY_MSET, T(2))
    matched, events = led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"])]), T(3))
    assert matched == {0: "e002"}
    assert [ev.kind for ev in events] == ["born"]
    assert led.get("e001").status == "forgotten"      # the old record is untouched
    assert led.get("e002").status == "active"


# --------------------------------------------------------------------------- WEAKENED / RECOVERED
def test_weakened_below_fraction_of_peak_then_recovered():
    """Strength below WEAKENED_FRACTION x own peak flips status to 'weakened' with one
    event; climbing back over the line flips it back to 'active' with a 'recovered'
    event. The reference is the engram's OWN peak, so this is content-driven."""
    led = EngramLedger()
    strong = mk_membrane(0, ["a", "b", "c"], permeability=0.05)   # strength ≈ 13.86
    weak = mk_membrane(0, ["a", "b", "c"], permeability=0.95)     # strength ≈ 1.39
    peak = membrane_strength(0.05, 3)
    assert membrane_strength(0.95, 3) < WEAKENED_FRACTION * peak  # scenario sanity

    led.reconcile(mk_mset([strong]), T(1))
    matched, events = led.reconcile(mk_mset([weak]), T(2))
    e = led.get("e001")
    assert matched == {0: "e001"}
    assert [ev.kind for ev in events] == ["weakened"]
    assert e.status == "weakened"
    assert e.peak_strength == pytest.approx(peak)     # peak is remembered through the dip

    # weakened engrams are still living and still match
    assert [x.engram_id for x in led.living()] == ["e001"]

    matched, events = led.reconcile(mk_mset([strong]), T(3))
    assert matched == {0: "e001"}
    assert [ev.kind for ev in events] == ["recovered"]
    assert led.get("e001").status == "active"


def test_weakened_event_fires_once_while_status_holds():
    """Staying weak across epochs does not re-emit 'weakened': the transition is edge-
    triggered, not level-triggered."""
    led = EngramLedger()
    strong = mk_membrane(0, ["a", "b", "c"], permeability=0.05)
    weak = mk_membrane(0, ["a", "b", "c"], permeability=0.95)
    led.reconcile(mk_mset([strong]), T(1))
    led.reconcile(mk_mset([weak]), T(2))
    _, events = led.reconcile(mk_mset([weak]), T(3))
    assert events == []
    assert led.get("e001").status == "weakened"


# --------------------------------------------------------------------------- GREEDY MATCH DETERMINISM
def test_equal_jaccard_two_membranes_tie_breaks_by_membrane_index():
    """Two membranes with EQUAL Jaccard to one engram: the lower membrane index claims
    the lineage; the other births a new engram. Deterministic by construction."""
    led = EngramLedger(jaccard_match=0.3)
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c", "d"])]), T(1))
    # both membranes share exactly 2 of 6 union members with e001: J = 1/3 each
    m0 = mk_membrane(0, ["a", "b", "x", "y"])
    m1 = mk_membrane(1, ["c", "d", "p", "q"])
    matched, events = led.reconcile(mk_mset([m0, m1]), T(2))
    assert matched == {0: "e001", 1: "e002"}
    assert _jaccard(m0.member_ids, ["a", "b", "c", "d"]) == pytest.approx(
        _jaccard(m1.member_ids, ["a", "b", "c", "d"]))  # the tie is real
    assert led.get("e001").member_ids == ["a", "b", "x", "y"]
    kinds = sorted(ev.kind for ev in events)
    assert kinds == ["born", "evolved"]


def test_equal_jaccard_two_engrams_tie_breaks_by_engram_id():
    """One membrane equally overlapping two living engrams goes to the lexicographically
    smaller engram id; the loser is forgotten this epoch."""
    led = EngramLedger(jaccard_match=0.3)
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b"]), mk_membrane(1, ["c", "d"])]), T(1))
    # {a,c}: J = 1/3 to e001 ({a,b}) and 1/3 to e002 ({c,d})
    matched, events = led.reconcile(mk_mset([mk_membrane(0, ["a", "c"])]), T(2))
    assert matched == {0: "e001"}
    assert led.get("e001").member_ids == ["a", "c"]
    assert led.get("e002").status == "forgotten"
    assert sorted(ev.kind for ev in events) == ["evolved", "forgotten"]


def test_reconciliation_is_reproducible_across_fresh_ledgers():
    """The whole reconciliation is a pure function of (ledger state, mset, t): replaying
    the identical epoch sequence on a fresh ledger yields identical ids, statuses and
    changelogs."""
    def run():
        led = EngramLedger(jaccard_match=0.3)
        out = []
        out.append(led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"]),
                                          mk_membrane(1, ["d", "e"])]), T(1)))
        out.append(led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "z"])]), T(2)))
        snap = {eid: (e.status, list(e.member_ids), [ev.kind for ev in e.changelog])
                for eid, e in led.engrams.items()}
        return [m for m, _ in out], snap

    maps1, snap1 = run()
    maps2, snap2 = run()
    assert maps1 == maps2
    assert snap1 == snap2


# --------------------------------------------------------------------------- MAJORITY CLASS
def test_majority_class_all_semantic():
    """All members semantic → engram class 'semantic'."""
    led = EngramLedger()
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"])]), T(1),
                  class_of_node={"a": "semantic", "b": "semantic", "c": "semantic"})
    assert led.get("e001").memory_class == "semantic"


def test_majority_class_one_third_procedural_argmax_wins():
    """Exactly 1/3 procedural where procedural is the argmax label (procedural-first tie
    break over episodic/semantic) → 'procedural'."""
    led = EngramLedger()
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"])]), T(1),
                  class_of_node={"a": "procedural", "b": "episodic", "c": "semantic"})
    assert led.get("e001").memory_class == "procedural"


def test_majority_class_procedural_majority_wins():
    """2/3 procedural is the outright argmax → 'procedural'."""
    led = EngramLedger()
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"])]), T(1),
                  class_of_node={"a": "procedural", "b": "procedural", "c": "semantic"})
    assert led.get("e001").memory_class == "procedural"


def test_majority_class_minority_procedural_stays_semantic():
    """A single procedural among a semantic argmax majority does NOT flip the class."""
    led = EngramLedger()
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"])]), T(1),
                  class_of_node={"a": "procedural", "b": "semantic", "c": "semantic"})
    assert led.get("e001").memory_class == "semantic"


def test_majority_class_empty_or_none_map_defaults_semantic():
    """No class map (None) and an empty map both default the engram to 'semantic';
    unmapped node ids individually default to 'semantic' too."""
    led = EngramLedger()
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b"])]), T(1), class_of_node=None)
    assert led.get("e001").memory_class == "semantic"

    led2 = EngramLedger()
    led2.reconcile(mk_mset([mk_membrane(0, ["a", "b"])]), T(1), class_of_node={})
    assert led2.get("e001").memory_class == "semantic"

    assert _majority_class(["a", "b"], {"zz": "procedural"}) == "semantic"


def test_majority_class_reevaluated_on_continuation():
    """The class is recomputed each epoch from the CURRENT members, so an evolved
    membership can legitimately change the engram's t-class."""
    led = EngramLedger()
    cls = {"a": "semantic", "b": "semantic", "c": "semantic",
           "d": "procedural", "e": "procedural"}
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"])]), T(1), class_of_node=cls)
    assert led.get("e001").memory_class == "semantic"
    # {a,b,d,e} vs {a,b,c}: Jaccard = 2/5 = 0.4 >= 0.3 → same lineage, new class mix
    matched, _ = led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "d", "e"])]), T(2),
                               class_of_node=cls)
    assert matched == {0: "e001"}
    assert led.get("e001").memory_class == "procedural"


# --------------------------------------------------------------------------- forgetting_curves
def test_forgetting_curves_one_sample_per_epoch_zero_on_forgotten():
    """forgetting_curves maps engram_id -> [(iso_t, strength)]: one sample is appended at
    every reconcile the engram participates in, and the forgetting epoch appends exactly
    (t, 0.0)."""
    led = EngramLedger()
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"], permeability=0.1)]), T(1))
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b", "c"], permeability=0.2)]), T(2))
    led.reconcile(EMPTY_MSET, T(3))

    curves = led.forgetting_curves()
    assert set(curves) == {"e001"}
    curve = curves["e001"]
    assert len(curve) == 3
    assert [t for t, _ in curve] == [iso(T(1)), iso(T(2)), iso(T(3))]
    assert curve[0][1] == pytest.approx(round(membrane_strength(0.1, 3), 3))
    assert curve[1][1] == pytest.approx(round(membrane_strength(0.2, 3), 3))
    assert curve[2][1] == 0.0


def test_forgetting_curves_returns_copies_sorted_by_id():
    """The curves view is sorted by engram id and returns list copies — mutating the
    returned trajectory must not corrupt the ledger."""
    led = EngramLedger()
    led.reconcile(mk_mset([mk_membrane(0, ["a", "b"]), mk_membrane(1, ["c", "d"])]), T(1))
    curves = led.forgetting_curves()
    assert list(curves) == ["e001", "e002"]
    curves["e001"].append(("tampered", -1.0))
    assert len(led.get("e001").strength_history) == 1


# --------------------------------------------------------------------------- validation
def test_jaccard_match_validation_rejects_outside_unit_interval():
    """jaccard_match must lie in (0, 1]: 0, negatives, and > 1 all raise ValueError;
    the boundary 1.0 and small positive values are accepted."""
    for bad in (0.0, -0.2, 1.0000001, 1.5):
        with pytest.raises(ValueError):
            EngramLedger(jaccard_match=bad)
    assert EngramLedger(jaccard_match=1.0).jaccard_match == 1.0
    assert EngramLedger(jaccard_match=1e-9).jaccard_match == pytest.approx(1e-9)


# --------------------------------------------------------------------------- integration
def test_reconcile_over_form_membranes_planted_two_block_graph():
    """End-to-end determinism on a planted graph: two 3-cliques joined by one weak bond
    form two near-impermeable membranes; the ledger births two engrams, then continues
    both (same ids, no events) when the identical graph is re-formed next epoch."""
    W = np.zeros((6, 6))
    for i, j in [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]:
        W[i, j] = W[j, i] = 1.0
    W[2, 3] = W[3, 2] = 0.02
    ids = [f"n{i}" for i in range(6)]

    mset1 = form_membranes(sp.csr_matrix(W), ids, m_override=2)
    assert sorted(sorted(m.member_ids) for m in mset1.membranes) == \
        [["n0", "n1", "n2"], ["n3", "n4", "n5"]]

    led = EngramLedger()
    matched1, events1 = led.reconcile(mset1, T(1))
    assert sorted(matched1.values()) == ["e001", "e002"]
    assert [ev.kind for ev in events1] == ["born", "born"]

    mset2 = form_membranes(sp.csr_matrix(W), ids, m_override=2)
    matched2, events2 = led.reconcile(mset2, T(2))
    assert sorted(matched2.values()) == ["e001", "e002"]   # lineage held
    assert events2 == []                                    # nothing changed
    for e in led.living():
        assert e.status == "active"
        assert len(e.strength_history) == 2
