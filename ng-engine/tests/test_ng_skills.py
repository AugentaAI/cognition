"""Tests for cognition/ng_engine/skills.py — skill induction from stable procedural engrams.

Deterministic: fixed timestamps, no randomness, no network, no LLM. Engrams are built by
reconciling planted Membrane/MembraneSet objects across explicit epochs (so 'stability' is a
real multi-epoch history, not a mock), then skills are induced from the resulting ledger.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from cognition.ng_engine.engram import EngramLedger
from cognition.ng_engine.membrane import Membrane, MembraneSet
from cognition.ng_engine.skills import (
    Skill, SkillInductionConfig, _norm, approve_skills, induce_skills,
)


# --------------------------------------------------------------------------- helpers
def T(day: int) -> datetime:
    return datetime(2026, 1, day, 12, 0, 0, tzinfo=timezone.utc)


def mk_membrane(index: int, member_ids, permeability: float = 0.1) -> Membrane:
    ids = list(member_ids)
    return Membrane(index=index, member_ids=ids, memberships={i: 1.0 for i in ids},
                    permeability=permeability, core_id=ids[0])


def mk_mset(membranes) -> MembraneSet:
    ids = sorted({i for m in membranes for i in m.member_ids})
    labels = np.full(len(ids), -1, dtype=int)
    for m in membranes:
        for nid in m.member_ids:
            labels[ids.index(nid)] = m.index
    return MembraneSet(ids=ids, labels=labels, membranes=list(membranes),
                       eigenvalues=np.zeros(0))


# A three-step deploy procedure (distinct steps) + one semantic fact, with per-node class/text.
STEPS = {
    "p1": "run the database migration",
    "p2": "build and push the container image",
    "p3": "roll the service to the new image",
}
CLASS_OF = {"p1": "procedural", "p2": "procedural", "p3": "procedural",
            "s1": "semantic", "s2": "semantic"}
TEXT_OF = {**STEPS, "s1": "the API paginates by cursor", "s2": "results page by a cursor token"}
ORDER = {"p1": 1.0, "p2": 2.0, "p3": 3.0}     # planted step order


def stable_procedural_ledger(epochs: int = 3, permeability: float = 0.1) -> EngramLedger:
    """Reconcile a procedural membrane {p1,p2,p3} across `epochs` consolidations (a workflow
    practised repeatedly) so the engram accrues a real multi-epoch strength history."""
    led = EngramLedger()
    mset = mk_mset([mk_membrane(0, ["p1", "p2", "p3"], permeability)])
    for d in range(1, epochs + 1):
        led.reconcile(mset, T(d), class_of_node=CLASS_OF, text_of_node=TEXT_OF)
    return led


# --------------------------------------------------------------------------- happy path
def test_stable_procedural_engram_induces_one_skill_with_ordered_steps():
    led = stable_procedural_ledger(epochs=3)
    skills = induce_skills(led, TEXT_OF, order_key=ORDER)

    assert len(skills) == 1
    sk = skills[0]
    assert isinstance(sk, Skill)
    assert sk.skill_id == "s001"
    assert sk.steps == [STEPS["p1"], STEPS["p2"], STEPS["p3"]]   # ordered by ORDER
    assert sk.engram_ids == ["e001"]                            # provenance
    assert sk.epochs_stable == 3
    assert sk.status == "proposed"                              # human gate not yet passed
    assert sk.prose_source == "structural"


def test_order_key_absent_falls_back_to_member_id_order():
    led = stable_procedural_ledger(epochs=3)
    skills = induce_skills(led, TEXT_OF, order_key=None)
    # member ids p1<p2<p3 lexically, so the fallback order matches the planted order here
    assert skills[0].steps == [STEPS["p1"], STEPS["p2"], STEPS["p3"]]


# --------------------------------------------------------------------------- gates
def test_unstable_engram_below_min_epochs_does_not_qualify():
    led = stable_procedural_ledger(epochs=2)               # only 2 epochs; default gate is 3
    assert induce_skills(led, TEXT_OF, order_key=ORDER) == []


def test_lower_min_epochs_admits_the_same_engram():
    led = stable_procedural_ledger(epochs=2)
    cfg = SkillInductionConfig(min_epochs_stable=2)
    assert len(induce_skills(led, TEXT_OF, cfg, order_key=ORDER)) == 1


def test_leaky_high_permeability_membrane_is_rejected():
    """A leaky membrane (high permeability) is weak and does not certify a skill — rejected on
    both the strength and the permeability gates."""
    led = stable_procedural_ledger(epochs=3, permeability=10.0)
    assert induce_skills(led, TEXT_OF, order_key=ORDER) == []


def test_semantic_engram_never_becomes_a_skill():
    led = EngramLedger()
    mset = mk_mset([mk_membrane(0, ["s1", "s2"])])
    for d in range(1, 4):
        led.reconcile(mset, T(d), class_of_node=CLASS_OF, text_of_node=TEXT_OF)
    assert led.engrams["e001"].memory_class == "semantic"
    assert induce_skills(led, TEXT_OF, order_key=ORDER) == []


def test_min_steps_filters_single_step_procedures():
    """A procedural engram whose members collapse to one distinct step is a fact, not a skill."""
    led = EngramLedger()
    mset = mk_mset([mk_membrane(0, ["p1", "p1b"])])
    dup_text = {"p1": STEPS["p1"], "p1b": STEPS["p1"] + " (again, day 2)"}
    cls = {"p1": "procedural", "p1b": "procedural"}
    for d in range(1, 4):
        led.reconcile(mset, T(d), class_of_node=cls, text_of_node=dup_text)
    # the two members normalize to the SAME step -> only 1 distinct step -> below min_steps=2
    assert induce_skills(led, dup_text, order_key={"p1": 1.0, "p1b": 2.0}) == []


def test_forgotten_engram_is_excluded():
    led = stable_procedural_ledger(epochs=3)
    # a later epoch with an empty membrane set forgets the engram
    led.reconcile(MembraneSet(ids=[], labels=np.zeros(0, dtype=int), membranes=[],
                              eigenvalues=np.zeros(0)), T(9))
    assert led.engrams["e001"].status == "forgotten"
    assert induce_skills(led, TEXT_OF, order_key=ORDER) == []


# --------------------------------------------------------------------------- merging
def test_overlapping_procedural_engrams_merge_into_one_skill():
    """Two procedural engrams sharing members (a workflow re-formed under a new lineage, or two
    facets of one procedure) merge into a single skill with combined provenance and steps."""
    led = EngramLedger()
    # epoch 1..3: engram A = {p1,p2,p3}; engram B = {p2,p3,p4} (overlap p2,p3 -> jaccard 0.5)
    text = {**TEXT_OF, "p4": "verify the rollout is healthy"}
    cls = {**CLASS_OF, "p4": "procedural"}
    order = {**ORDER, "p4": 4.0}
    mset = mk_mset([mk_membrane(0, ["p1", "p2", "p3"]),
                    mk_membrane(1, ["p2", "p3", "p4"])])
    for d in range(1, 4):
        led.reconcile(mset, T(d), class_of_node=cls, text_of_node=text)
    skills = induce_skills(led, text, order_key=order, cfg=SkillInductionConfig(merge_jaccard=0.3))
    assert len(skills) == 1
    sk = skills[0]
    assert sk.engram_ids == ["e001", "e002"]
    assert sk.steps == [STEPS["p1"], STEPS["p2"], STEPS["p3"], "verify the rollout is healthy"]


def test_merge_disabled_keeps_engrams_separate():
    led = EngramLedger()
    text = {**TEXT_OF, "p4": "verify the rollout is healthy"}
    cls = {**CLASS_OF, "p4": "procedural"}
    order = {**ORDER, "p4": 4.0}
    mset = mk_mset([mk_membrane(0, ["p1", "p2", "p3"]),
                    mk_membrane(1, ["p2", "p3", "p4"])])
    for d in range(1, 4):
        led.reconcile(mset, T(d), class_of_node=cls, text_of_node=text)
    skills = induce_skills(led, text, order_key=order, cfg=SkillInductionConfig(merge_jaccard=0.0))
    assert len(skills) == 2
    assert [s.skill_id for s in skills] == ["s001", "s002"]


# --------------------------------------------------------------------------- approval gate
def test_approve_flips_status_and_default_leaves_proposed():
    led = stable_procedural_ledger(epochs=3)
    proposed = induce_skills(led, TEXT_OF, order_key=ORDER)
    assert proposed[0].status == "proposed"

    approved = induce_skills(led, TEXT_OF, order_key=ORDER, approve=True)
    assert approved[0].status == "approved"


def test_approve_skills_by_id():
    led = stable_procedural_ledger(epochs=3)
    skills = induce_skills(led, TEXT_OF, order_key=ORDER)
    n = approve_skills(skills, ["s001", "sZZZ"])       # sZZZ ignored
    assert n == 1
    assert skills[0].status == "approved"


# --------------------------------------------------------------------------- determinism / config
def test_induction_is_deterministic():
    a = induce_skills(stable_procedural_ledger(3), TEXT_OF, order_key=ORDER)
    b = induce_skills(stable_procedural_ledger(3), TEXT_OF, order_key=ORDER)
    assert [(s.skill_id, s.title, tuple(s.steps), tuple(s.engram_ids)) for s in a] == \
           [(s.skill_id, s.title, tuple(s.steps), tuple(s.engram_ids)) for s in b]


def test_norm_collapses_recur_suffix_and_whitespace():
    assert _norm("run  the   migration (again, day 4)") == "run the migration"
    assert _norm("Run The Migration") == "run the migration"


def test_config_validation_rejects_bad_values():
    with pytest.raises(ValueError):
        SkillInductionConfig(min_epochs_stable=0).validate()
    with pytest.raises(ValueError):
        SkillInductionConfig(merge_jaccard=1.5).validate()
