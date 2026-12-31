"""Skills and agent roles render in a PROFESSIONAL, inducible format
that a coding agent can load directly — loader frontmatter is name+description only, NG metadata
is confined to a provenance footer / sidecar, and NO file carries extractive material."""
import re
from datetime import datetime, timezone

from cognition.ng_engine.agents import AgentRole, render_agent_role, role_slug
from cognition.ng_engine.engram import Engram
from cognition.ng_engine.skills import Skill, render_skill_md, skill_dirname, skill_slug

T0 = datetime(2026, 7, 12, tzinfo=timezone.utc)
NOISE = ["used exec", "tools.", "await ", "const ", "thread_id:", "exec_command(", '{"cmd"',
         "/Users/", "/home/", "structural_label", "prose_source:", "skill_id:", "role_id:"]


def _clean(s):
    return not any(m in s for m in NOISE)


def _frontmatter_keys(md):
    m = re.match(r"^---\n(.*?)\n---\n", md, re.DOTALL)
    assert m, "no YAML frontmatter block"
    return [ln.split(":", 1)[0] for ln in m.group(1).splitlines() if ln.strip() and not ln[0].isspace()]


def _skill():
    return Skill(skill_id="sk3", title="searched codebase edited status ran git",
                 steps=["Searched the codebase", "Ran git status", "Edited app.ts",
                        "Asked the user to confirm: Deploy target"],
                 engram_ids=["m1", "m2"], member_ids=["n1", "n2", "n3"], strength=0.8,
                 epochs_stable=3, born_t=T0, description="A 4-step procedure — Searched the codebase; Ran git status; …",
                 quality=0.71, status="proposed")


def _role_and_maps():
    e1 = Engram(engram_id="m1", member_ids=["n1"], core_id="n1",
                summary="Order-lifecycle states and their transitions", born_t=T0,
                memory_class="semantic", strength=0.9)
    e2 = Engram(engram_id="m2", member_ids=["n2"], core_id="n2",
                summary="Deploy checklist for the support agent", born_t=T0,
                memory_class="procedural", strength=0.7)
    sk = _skill()
    role = AgentRole(role_id="rl1", title="deploy checklist support", mandate=
                     "An agent for the customer-support domain that commands 2 memory areas and 1 skill. "
                     "Knows: order-lifecycle states. Can: deploy checklist.",
                     engram_ids=["m1", "m2"], skill_ids=["sk3"], member_ids=["n1", "n2", "n3"],
                     sigma_c={"department": "customer-support"}, centroid=[0.1] * 512, strength=0.9,
                     born_t=T0, competency=0.66)
    return role, {"m1": e1, "m2": e2}, {"sk3": sk}


def test_skill_md_is_professional_and_clean():
    md = render_skill_md(_skill())
    assert _frontmatter_keys(md) == ["name", "description"], "loader frontmatter must be name+description only"
    assert _clean(md), "skill file leaked extractive/NG-internal material"
    assert "## Steps" in md and "## When to use" in md
    assert "1. Searched the codebase" in md
    # NG provenance is present but confined to the trailing HTML comment (invisible to the loader)
    assert "<!-- ng-provenance:" in md and md.index("ng-provenance") > md.index("## When to use")
    assert skill_slug(_skill()) == "searched-codebase-edited-status-ran-git"
    assert skill_dirname(_skill()) == "sk3-searched-codebase-edited-status-ran-git"


def test_agent_role_bundle_is_professional_and_clean():
    role, ebi, sbi = _role_and_maps()
    files = render_agent_role(role, ebi, sbi)
    assert set(files) == {"AGENT.md", "skills.md", "knowledge.md", "induction.json"}
    for fname, content in files.items():
        assert _clean(content), f"{fname} leaked extractive/NG-internal material"

    agent = files["AGENT.md"]
    assert _frontmatter_keys(agent) == ["name", "description"], "loader frontmatter must be name+description only"
    assert role_slug(role) == "customer-support-agent"
    assert "customer-support" in files["induction.json"]
    # the 512-float centroid lives in induction.json, NEVER in loader frontmatter
    assert "centroid" in files["induction.json"] and "centroid" not in agent.split("---\n")[1]
    # skills manifest links resolve to the skill's on-disk dir
    assert f"../../skills/{skill_dirname(sbi['sk3'])}/SKILL.md" in files["skills.md"]
    # knowledge manifest surfaces the engram summaries by class
    assert "Order-lifecycle states" in files["knowledge.md"]


def test_no_corpus_specific_leak_in_role_name():
    """Role display name is generic (department-derived), not a hardcoded corpus prefix."""
    role, ebi, sbi = _role_and_maps()
    assert role_slug(role) == "customer-support-agent"
    assert render_agent_role(role, ebi, sbi)["AGENT.md"].startswith("---\nname: customer-support-agent\n")
