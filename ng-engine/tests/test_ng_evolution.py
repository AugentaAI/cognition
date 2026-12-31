"""NG second-order evolution: skills and agent roles gain lineage, trajectories, and persist.

The emergence chain the design names — bond strength → membrane saliency → engram informativeness
→ skill quality → agent competency — is now stateful at every rung. This exercises: per-epoch
skill/role induction into lineage ledgers, the quality/competency trajectories, stable identity
across epochs, persistence across NG executions (resume ≡ genesis), the quality/competency
formulas, and the flag-off default (no change).
"""
from datetime import datetime, timedelta, timezone

import numpy as np

from cognition.ng_engine import (Activation, AgentRole, Engram, ExpNode, NGConfig, Skill,
                             embedding_source_from, replay, resume, role_competency,
                             skill_quality, snapshot)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
D = 24
# membrane_fold="flat": the fold is not this suite's subject and these fixtures sit below the
# recursive floor (2 * membrane_min_cluster = 8), where every part collapses to ONE membrane.
CFG = NGConfig(k=4, min_semantic=0.22, gap_prominence=1.1, kmax=12, consolidate_every_days=7.0,
                 min_membrane_size=2, evolve_skills_roles=True, evolve_skill_min_epochs=3,
                 evolve_role_bridge_min=0.05, membrane_fold="flat")
CFG_OFF = NGConfig(k=4, min_semantic=0.22, gap_prominence=1.1, kmax=12,
                     consolidate_every_days=7.0, min_membrane_size=2,
                     membrane_fold="flat")                      # evolve off (default)


def _u(*terms):
    v = np.zeros(D)
    for d, w in terms:
        v[d] += w
    return v / np.linalg.norm(v)


def _node(dept, cls, nid, txt, emb):
    return ExpNode(nid, txt, T0, emb, frame={"class": cls, "sigma_c": {"department": dept}})


def _corpus():
    nodes = [
        _node("engineering", "procedural", "dep0", "run the database migration", _u((0, 1), (1, 1))),
        _node("engineering", "procedural", "dep1", "build the container image", _u((0, 1), (2, 1))),
        _node("engineering", "procedural", "dep2", "roll the deployment", _u((0, 1), (3, 1))),
        _node("ops", "procedural", "ops0", "schedule the maintenance window", _u((7, 1), (8, 1))),
        _node("ops", "procedural", "ops1", "post to the status page", _u((7, 1), (9, 1))),
        _node("engineering", "semantic", "api0", "the list endpoint uses a cursor token", _u((10, 1), (11, 1))),
        _node("engineering", "semantic", "api1", "rate limits are 1000 req per hour", _u((10, 1), (12, 1))),
    ]
    acts = []
    for day in [1, 4, 8, 11, 15, 18, 22, 25]:
        acts.append(Activation(T0 + timedelta(days=day), ["dep0", "dep1", "dep2"]))
        acts.append(Activation(T0 + timedelta(days=day), ["ops0", "ops1"]))
    for day in [3, 17]:
        acts.append(Activation(T0 + timedelta(days=day), ["api0", "api1"]))
    return nodes, acts


def test_skills_and_roles_gain_lineage_and_trajectories():
    nodes, acts = _corpus()
    st = replay(nodes, acts, T0 + timedelta(days=28), CFG)

    assert st.summary()["skills_living"] >= 1
    assert st.summary()["roles_living"] >= 1

    # stable lineage ids and a recorded state trajectory per unit
    for s in st.skill_ledger.living():
        assert s.skill_id.startswith("sk")
        assert len(s.quality_history) >= 1 and s.quality > 0
    for r in st.role_ledger.living():
        assert r.role_id.startswith("rl")
        assert len(r.competency_history) == st.epochs        # one sample per neuro-epoch
        assert r.competency > 0

    tr = st.trajectories()
    assert set(tr) == {"engrams", "skills", "roles"}
    assert tr["roles"] and all(len(c) >= 1 for c in tr["roles"].values())


def test_competency_is_a_function_of_skills_and_engrams():
    nodes, acts = _corpus()
    st = replay(nodes, acts, T0 + timedelta(days=28), CFG)
    roles = list(st.role_ledger.living())
    with_skill = [r for r in roles if r.skill_ids]
    knowledge_only = [r for r in roles if not r.skill_ids]
    assert with_skill and knowledge_only
    # a role that can DO something (has a skill) out-competes a knowledge-only role
    assert max(r.competency for r in with_skill) > max(r.competency for r in knowledge_only)
    # and its competency rose across epochs at the moment its skill was induced
    r = max(with_skill, key=lambda r: r.competency)
    comps = [c for _, c in r.competency_history]
    assert comps[-1] > comps[0]


def test_roles_persist_across_executions_resume_equals_genesis():
    nodes, acts = _corpus()
    genesis = replay(nodes, acts, T0 + timedelta(days=28), CFG)

    t1 = T0 + timedelta(days=7)                                # a cadence instant
    s1 = replay(nodes, acts, t1, CFG)
    resumed = resume(snapshot(s1), [], [a for a in acts if a.timestamp > t1],
                     T0 + timedelta(days=28), CFG, embedding_source=embedding_source_from(nodes))

    assert sorted(resumed.role_ledger.roles) == sorted(genesis.role_ledger.roles)   # same identities
    assert sorted(resumed.skill_ledger.skills) == sorted(genesis.skill_ledger.skills)
    assert resumed.summary() == genesis.summary()
    for rid, r in genesis.role_ledger.roles.items():
        assert resumed.role_ledger.roles[rid].competency_history == r.competency_history


def test_evolution_is_deterministic():
    nodes, acts = _corpus()
    a = replay(nodes, acts, T0 + timedelta(days=28), CFG).trajectories()
    b = replay(nodes, acts, T0 + timedelta(days=28), CFG).trajectories()
    assert a == b


def test_flag_off_leaves_ledgers_empty():
    nodes, acts = _corpus()
    st = replay(nodes, acts, T0 + timedelta(days=28), CFG_OFF)
    assert st.skill_ledger.skills == {} and st.role_ledger.roles == {}
    assert st.summary()["skills_living"] == 0 and st.summary()["roles_living"] == 0


def test_quality_and_competency_formulas_chain():
    # skill_quality rises with source-engram strength; role_competency rises with skill quality
    def eng(eid, strength):
        return Engram(engram_id=eid, born_t=T0, member_ids=[f"{eid}m"], summary="", core_id=f"{eid}m",
                      memory_class="procedural", strength=strength)
    weak, strong = eng("e1", 1.0), eng("e2", 10.0)
    steps = ["a", "b", "c"]
    sk_weak = Skill("s1", "t", steps, ["e1"], ["e1m"], 1.0, 3, T0)
    sk_strong = Skill("s2", "t", steps, ["e2"], ["e2m"], 10.0, 3, T0)
    q_weak = skill_quality(sk_weak, {"e1": weak})
    q_strong = skill_quality(sk_strong, {"e2": strong})
    assert q_strong > q_weak > 0

    sk_strong.quality = q_strong
    role_with = AgentRole("r1", "t", "m", ["e2"], ["s2"], ["e2m"], {}, [], 10.0, T0)
    role_without = AgentRole("r2", "t", "m", ["e2"], [], ["e2m"], {}, [], 10.0, T0)
    c_with = role_competency(role_with, {"s2": sk_strong}, {"e2": strong})
    c_without = role_competency(role_without, {}, {"e2": strong})
    assert c_with > c_without      # the executable skill lifts competency above knowledge alone
