"""Procedural-core skill induction: a semantic-majority topic membrane with an embedded
how-to core still yields a skill (built from its procedural members only); a pure-fact membrane
does not."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from cognition.ng_engine.engram import EngramLedger
from cognition.ng_engine.membrane import Membrane, MembraneSet
from cognition.ng_engine.skills import SkillInductionConfig, induce_skills


def T(day): return datetime(2026, 1, day, 12, 0, 0, tzinfo=timezone.utc)

# 4 procedural how-to nodes + 6 semantic descriptive nodes -> majority SEMANTIC engram
CLASS_OF = {**{f"p{i}": "procedural" for i in range(1, 5)},
            **{f"s{i}": "semantic" for i in range(1, 7)}}
TEXT_OF = {
    "p1": "Check the library card against the reservation record.",
    "p2": "Scan the book's barcode and verify that the title matches the request.",
    "p3": "Print a loan receipt with the due date and renewal instructions.",
    "p4": "Mark the reservation as fulfilled in the circulation log.",
    **{f"s{i}": f"Descriptive background statement number {i} about the business context."
       for i in range(1, 7)},
}
ORDER = {f"p{i}": float(i) for i in range(1, 5)}


def _mset(members):
    ids = list(members)
    labels = np.zeros(len(ids), dtype=int)
    m = Membrane(index=0, member_ids=ids, memberships={i: 1.0 for i in ids},
                 permeability=0.1, core_id=ids[0])
    return MembraneSet(ids=ids, labels=labels, membranes=[m], eigenvalues=np.zeros(0))


def _semantic_majority_ledger():
    led = EngramLedger()
    members = list(CLASS_OF)                       # 4 procedural + 6 semantic -> semantic majority
    mset = _mset(members)
    for d in range(1, 4):
        led.reconcile(mset, T(d), class_of_node=CLASS_OF, text_of_node=TEXT_OF)
    return led


def test_semantic_engram_has_procedural_core():
    led = _semantic_majority_ledger()
    e = next(iter(led.engrams.values()))
    assert e.memory_class == "semantic"            # majority vote -> semantic
    assert sum(1 for m in e.member_ids if CLASS_OF[m] == "procedural") >= 4


def test_core_induction_off_by_default_yields_no_skill():
    led = _semantic_majority_ledger()
    cfg = SkillInductionConfig(min_epochs_stable=2)          # from_procedural_core defaults False
    assert induce_skills(led, TEXT_OF, cfg=cfg, order_key=ORDER, class_of_node=CLASS_OF) == []


def test_core_induction_on_yields_skill_from_procedural_members_only():
    led = _semantic_majority_ledger()
    cfg = SkillInductionConfig(min_epochs_stable=2, from_procedural_core=True, min_core=3)
    skills = induce_skills(led, TEXT_OF, cfg=cfg, order_key=ORDER, class_of_node=CLASS_OF)
    assert len(skills) == 1
    sk = skills[0]
    # steps come ONLY from procedural members, never the descriptive s* nodes
    assert all(mid.startswith("p") for mid in sk.member_ids), sk.member_ids
    assert not any("Descriptive background" in s for s in sk.steps)
    assert len(sk.steps) >= 3


def test_pure_fact_membrane_never_becomes_a_skill():
    led = EngramLedger()
    facts = {"s1": "semantic", "s2": "semantic", "s3": "semantic", "s4": "semantic"}
    text = {k: f"A durable fact number {k}." for k in facts}
    mset = _mset(list(facts))
    for d in range(1, 4):
        led.reconcile(mset, T(d), class_of_node=facts, text_of_node=text)
    cfg = SkillInductionConfig(min_epochs_stable=2, from_procedural_core=True, min_core=3)
    assert induce_skills(led, text, cfg=cfg, class_of_node=facts) == []   # no procedural core
