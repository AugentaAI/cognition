"""NG agent-role induction: the third synthesis rung (engrams → skills → roles).

Exercises the hybrid grouping on a bridged engram space:
  * DEPLOY + RELEASE (engineering, procedural) sit in two membranes joined by a surviving
    cross-membrane bond → they MERGE into one engineering role (several membranes → one role).
  * OPS (procedural) is bond-bridged to RELEASE too, but the Σc tiebreak SPLITS the component by
    department into a separate ops role.
  * API (engineering, semantic) is isolated → a knowledge-only role.
Plus: the task inducer, the proposed→approved gate, determinism, and the sampled LLM hook.
"""
from datetime import datetime, timedelta, timezone

import numpy as np

from cognition.ng_engine import (Activation, ExpNode, NGConfig, RoleInductionConfig,
                             SkillInductionConfig, approve_roles, induce_agent_roles,
                             induce_role_for_task, induce_skills, refine_role_with_llm, replay)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
D = 24
# membrane_fold="flat": the fold is not this suite's subject and these fixtures sit below the
# recursive floor (2 * membrane_min_cluster = 8), where every part collapses to ONE membrane.
CFG = NGConfig(consolidate_every_days=7.0, kmax=12, min_membrane_size=2,
               membrane_fold="flat")


def _u(*terms):
    v = np.zeros(D)
    for dim, w in terms:
        v[dim] += w
    return v / np.linalg.norm(v)


def _node(dept, cls, nid, text, emb):
    return ExpNode(nid, text, T0, emb, frame={"class": cls, "sigma_c": {"department": dept}})


def _corpus():
    nodes = [
        _node("engineering", "procedural", "dep0", "run the database migration", _u((0, 1), (1, 1))),
        _node("engineering", "procedural", "dep1", "build the container image", _u((0, 1), (2, 1))),
        _node("engineering", "procedural", "dep2", "roll the deployment", _u((0, 1), (3, 1))),
        _node("engineering", "procedural", "rel0", "cut the release branch", _u((4, 1), (5, 1), (3, 0.4))),
        _node("engineering", "procedural", "rel1", "tag the candidate build", _u((4, 1), (6, 1), (3, 0.4))),
        _node("ops", "procedural", "ops0", "schedule the maintenance window", _u((7, 1), (8, 1), (6, 0.4))),
        _node("ops", "procedural", "ops1", "post to the status page", _u((7, 1), (9, 1), (6, 0.4))),
        _node("engineering", "semantic", "api0", "the list endpoint uses a cursor token", _u((10, 1), (11, 1))),
        _node("engineering", "semantic", "api1", "rate limits are 1000 req per hour", _u((10, 1), (12, 1))),
    ]
    acts = []
    for day in [1, 4, 8, 11, 15, 18, 22, 25]:
        acts.append(Activation(T0 + timedelta(days=day), ["dep0", "dep1", "dep2"]))
        acts.append(Activation(T0 + timedelta(days=day), ["rel0", "rel1"]))
        acts.append(Activation(T0 + timedelta(days=day), ["ops0", "ops1"]))
    for day in [3, 17]:
        acts.append(Activation(T0 + timedelta(days=day), ["api0", "api1"]))
    return nodes, acts


def _built():
    nodes, acts = _corpus()
    state = replay(nodes, acts, T0 + timedelta(days=28), CFG)
    text = {n.node_id: n.text for n in nodes}
    order = {nid: i for i, nid in enumerate(["dep0", "dep1", "dep2", "rel0", "rel1", "ops0", "ops1"])}
    skills = induce_skills(state.ledger, text, cfg=SkillInductionConfig(min_epochs_stable=3),
                           order_key=order)
    return state, skills, nodes


def test_hybrid_grouping_merges_membranes_and_splits_by_department():
    state, skills, _ = _built()
    roles = induce_agent_roles(state, skills, cfg=RoleInductionConfig(bridge_min=0.05))
    assert len(roles) == 3

    eng = [r for r in roles if r.sigma_c.get("department") == "engineering"]
    ops = [r for r in roles if r.sigma_c.get("department") == "ops"]
    assert len(ops) == 1
    assert len(eng) == 2

    # the merged engineering role: two membranes (deploy + release), two skills
    merged = max(eng, key=lambda r: len(r.engram_ids))
    assert len(merged.engram_ids) == 2                       # deploy engram + release engram
    assert len(merged.skill_ids) == 2
    assert set(merged.member_ids) >= {"dep0", "dep2", "rel0", "rel1"}

    # ops split off despite being bond-bridged to release
    assert set(ops[0].engram_ids).isdisjoint(merged.engram_ids)
    assert {"ops0", "ops1"} <= set(ops[0].member_ids)

    # the isolated semantic membrane → a knowledge-only role (no skills)
    knowledge = [r for r in eng if not r.skill_ids]
    assert len(knowledge) == 1
    assert {"api0", "api1"} == set(knowledge[0].member_ids)


def test_inducer_selects_the_matching_role():
    state, skills, _ = _built()
    roles = induce_agent_roles(state, skills, cfg=RoleInductionConfig(bridge_min=0.05))

    deploy_task = _u((0, 1), (2, 1), (3, 1))
    top, score = induce_role_for_task(deploy_task, roles, top_k=1)[0]
    assert top.sigma_c.get("department") == "engineering" and len(top.engram_ids) == 2
    assert score > 0.3

    ops_task = _u((7, 1), (8, 1))
    top_ops, score_ops = induce_role_for_task(ops_task, roles, top_k=1)[0]
    assert top_ops.sigma_c.get("department") == "ops"
    assert score_ops > 0.3


def test_require_skill_drops_knowledge_only_roles():
    state, skills, _ = _built()
    roles = induce_agent_roles(state, skills,
                               cfg=RoleInductionConfig(bridge_min=0.05, require_skill=True))
    assert all(r.skill_ids for r in roles)
    assert len(roles) == 2                                   # the api knowledge-only role is gone


def test_roles_are_proposed_and_gated_by_a_human():
    state, skills, _ = _built()
    roles = induce_agent_roles(state, skills, cfg=RoleInductionConfig(bridge_min=0.05))
    assert all(r.status == "proposed" for r in roles)
    n = approve_roles(roles, [roles[0].role_id])
    assert n == 1 and roles[0].status == "approved"
    # approve=True path
    approved = induce_agent_roles(state, skills,
                                  cfg=RoleInductionConfig(bridge_min=0.05), approve=True)
    assert all(r.status == "approved" for r in approved)


def test_induction_is_deterministic():
    state, skills, _ = _built()
    a = induce_agent_roles(state, skills, cfg=RoleInductionConfig(bridge_min=0.05))
    b = induce_agent_roles(state, skills, cfg=RoleInductionConfig(bridge_min=0.05))
    key = lambda rs: [(r.role_id, tuple(r.engram_ids), tuple(r.skill_ids),
                       tuple(sorted(r.sigma_c.items())), tuple(r.member_ids)) for r in rs]
    assert key(a) == key(b)


class _FakeSummarizer:
    """Offline stand-in for the class-conditioned LLM: records the class it was asked for and
    returns a deterministic imperative string, and — like the real summarizer — records a
    `decisions[engram_id] = (method, ok, score)` entry so callers can tell genuine LLM synthesis
    from an extractive fallback. Here every pass reports 'llm' (no network)."""
    def __init__(self, method="llm"):
        self.current_class = None
        self.seen_classes = []
        self.decisions = {}
        self._method = method

    def summarize(self, cluster, obs_by_id, emb_by_id):
        self.seen_classes.append(self.current_class)
        mid = cluster.cluster_id
        self.decisions[mid] = (self._method, True, 1.0)
        return type("_M", (), {"summary": f"[{self.current_class}] {len(cluster.member_ids)} nodes",
                               "engram_id": mid})()


def test_llm_refinement_is_a_labelled_two_pass_hook():
    state, skills, nodes = _built()
    roles = induce_agent_roles(state, skills, cfg=RoleInductionConfig(bridge_min=0.05))
    merged = max((r for r in roles if r.sigma_c.get("department") == "engineering"),
                 key=lambda r: len(r.engram_ids))
    obs = {n.node_id: n for n in nodes}
    emb = {nid: state.emb[p] for p, nid in enumerate(state.ids)}
    skill_members = [m for s in skills if s.skill_id in merged.skill_ids for m in s.member_ids]

    summ = _FakeSummarizer()
    refined = refine_role_with_llm(merged, summ, obs, emb, skill_member_ids=skill_members)
    assert refined.prose_source == "llm"
    assert "role" in summ.seen_classes and "role_title" in summ.seen_classes   # two passes
    assert refined.mandate.startswith("[role]")


def test_modularity_grouping_is_valid_and_deterministic():
    """The 'modularity' grouping must cover every living engram, produce valid roles, and be
    deterministic (same role ids + engram sets across runs) — avoiding union-find
    collapsing a densely cross-bonded engram space into one mega-role."""
    state, skills, nodes = _built()
    cfg = RoleInductionConfig(bridge_min=0.05, grouping="modularity")
    a = induce_agent_roles(state, skills, cfg=cfg)
    b = induce_agent_roles(state, skills, cfg=cfg)
    assert a, "modularity grouping produced no roles"
    sig = lambda rs: [(r.role_id, tuple(r.engram_ids)) for r in rs]
    assert sig(a) == sig(b)                                   # deterministic
    # every role's engrams are a subset of the living set; no engram appears in two roles' cores
    seen = set()
    for r in a:
        assert not (set(r.engram_ids) & seen), "an engram leaked into two roles"
        seen |= set(r.engram_ids)


def test_grouping_config_rejects_unknown_mode():
    import pytest
    with pytest.raises(ValueError):
        RoleInductionConfig(grouping="clustery").validate()


def test_render_agent_role_is_structured_scaffold_and_drops_junk():
    """A role renders as a STRUCTURED scaffold (identity/objective/responsibilities/knowledge/
    capabilities/scope/escalation) filled from its components; a junk engram is withheld from it."""
    from cognition.ng_engine.agents import render_agent_role
    state, skills, nodes = _built()
    roles = induce_agent_roles(state, skills,
                               cfg=RoleInductionConfig(bridge_min=0.05, grouping="modularity"))
    role = max(roles, key=lambda r: len(r.engram_ids))
    eng_by_id = dict(state.ledger.engrams)
    sk_by_id = {s.skill_id: s for s in skills}
    junk_eid = role.engram_ids[0]
    eng_by_id[junk_eid].quality_verdict = "junk"          # must be withheld from the scaffold
    md = render_agent_role(role, eng_by_id, sk_by_id)["AGENT.md"]
    for sec in ["## 1. Role Identity", "## 2. Primary Objective", "## 3. Responsibilities",
                "## 4. Knowledge", "## 5. Capabilities", "## 6. Scope & Authority",
                "## 7. Uncertainty & Escalation"]:
        assert sec in md, f"missing scaffold section {sec!r}"
    assert eng_by_id[junk_eid].summary not in md          # junk knowledge does not reach the scaffold


class _PartialSummarizer(_FakeSummarizer):
    """Synthesizes the MANDATE (class 'role') but only extractive-falls-back on the TITLE
    (class 'role_title') — models the common case where the title can't be faithfully synthesized."""
    def summarize(self, cluster, obs_by_id, emb_by_id):
        self._method = "llm" if self.current_class == "role" else "extractive_fallback"
        return super().summarize(cluster, obs_by_id, emb_by_id)


class _NoMandateSummarizer(_FakeSummarizer):
    """Extractive-falls-back on the MANDATE — the substance can't be synthesized, so the role must
    be withheld (structural), regardless of the title."""
    def summarize(self, cluster, obs_by_id, emb_by_id):
        self._method = "extractive_fallback" if self.current_class == "role" else "llm"
        return super().summarize(cluster, obs_by_id, emb_by_id)


def test_role_gates_on_mandate_and_title_is_composed_clean_never_extractive():
    """Emittability gates on the MANDATE (the substance). When only the mandate synthesizes,
    the role is 'llm' (emitted) and its TITLE is a CLEAN composed label — never the structural
    (possibly extractive) title."""
    state, skills, nodes = _built()
    roles = induce_agent_roles(state, skills, cfg=RoleInductionConfig(bridge_min=0.05))
    role = max(roles, key=lambda r: len(r.engram_ids))
    obs = {n.node_id: n for n in nodes}
    emb = {nid: state.emb[p] for p, nid in enumerate(state.ids)}
    struct_title = role.title
    refined = refine_role_with_llm(role, _PartialSummarizer(), obs, emb)
    assert refined.prose_source == "llm"                          # mandate synthesized → emittable
    assert refined.mandate.startswith("[role]")                   # substance is the LLM mandate
    assert refined.title != struct_title                          # NOT the structural/extractive title
    assert refined.title.endswith("Agent")                        # a clean composed department label


def test_role_withheld_when_mandate_not_synthesized():
    """If the MANDATE (substance) is not genuine LLM, the role is 'structural' (withheld in strict)."""
    state, skills, nodes = _built()
    roles = induce_agent_roles(state, skills, cfg=RoleInductionConfig(bridge_min=0.05))
    role = max(roles, key=lambda r: len(r.engram_ids))
    obs = {n.node_id: n for n in nodes}
    emb = {nid: state.emb[p] for p, nid in enumerate(state.ids)}
    refined = refine_role_with_llm(role, _NoMandateSummarizer(), obs, emb)
    assert refined.prose_source == "structural"
