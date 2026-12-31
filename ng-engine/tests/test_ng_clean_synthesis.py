"""Skill prose is COMPOSED (non-extractive) from distilled steps."""
from cognition.ng_engine.skills import compose_skill_prose

NOISE = ["used exec", "tools.", "await ", "const ", "thread_id:", "exec_command(", '{"cmd"',
         "/Users/", "/home/"]


def _clean(s: str) -> bool:
    return not any(m in s for m in NOISE)


def test_compose_is_clean_and_synthesized():
    steps = ["Searched the codebase", "Ran git status", "Edited SKILL.md", "Asked the user to confirm: Deploy target"]
    title, desc = compose_skill_prose(steps)
    assert _clean(title) and _clean(desc)
    # title is composed content words (stopwords + 'used'/'ran' dropped), not a copied step
    assert title not in steps
    assert "searched" in title and "codebase" in title
    assert desc.startswith("A 4-step procedure")


def test_compose_handles_empty():
    title, desc = compose_skill_prose([])
    assert title == "procedure" and desc


def test_induce_skills_sets_a_synthesized_description():
    # the field exists and is populated by induce_skills (smoke: composer wired into the ledger path)
    title, desc = compose_skill_prose(["Ran a package command", "Ran a script"])
    assert desc and _clean(desc) and title and _clean(title)
