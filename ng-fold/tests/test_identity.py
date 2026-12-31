"""Verify assignment against independent fixtures and permutations of their inputs."""
import ast
import json
import random
from fractions import Fraction
from pathlib import Path

import pytest

from cognition.ng_fold import (Formed, Identity, IdentityState, assign_identities, mint_id)
from cognition.ng_fold import identity as identity_module

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "engram-identity"
CASES = sorted(path.stem for path in FIXTURES.glob("*.json") if path.stem != "mint")
REQUIRED = {"unchanged", "growth", "shrink", "split", "merge", "many-to-many", "born", "retire",
            "tie-break", "genesis", "empty-new"}
NS = "org_1:ws_1"


def load(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def shuffled(mapping: dict, rng: random.Random) -> dict:
    keys = list(mapping)
    rng.shuffle(keys)
    return {key: mapping[key] for key in keys}


def run(case: dict, rng: random.Random = None):
    """The case through `assign_identities`; with `rng`, every mapping and member list arrives in
    a shuffled order, which the types preserve, so the algorithm iterates in that order."""
    state, formed = case["state"], case["formed"]
    if rng is not None:
        state = {**state, "identities": shuffled(
            {pid: {**ident, "members": rng.sample(ident["members"], len(ident["members"]))}
             for pid, ident in state["identities"].items()}, rng)}
        formed = shuffled({eid: rng.sample(members, len(members))
                           for eid, members in formed.items()}, rng)
    return assign_identities(IdentityState.from_dict(state), Formed.from_dict(formed),
                             same_lineage=case["same_lineage"])


def test_every_required_fixture_exists():
    assert REQUIRED <= set(CASES), f"missing fixtures: {sorted(REQUIRED - set(CASES))}"


@pytest.mark.parametrize("name", CASES)
def test_fixture(name):
    case = load(name)
    assert run(case).to_dict() == case["expected"]


@pytest.mark.parametrize("name", CASES)
def test_fixture_round_trips_and_mints_its_ids(name):
    """The JSON forms are canonical, and every id a fixture holds is the mint of its seq."""
    case = load(name)
    for record in (case["state"], case["expected"]["next_state"]):
        state = IdentityState.from_dict(record)
        assert state.to_dict() == record
        assert all(pid == mint_id(state.namespace, identity.seq)
                   for pid, identity in state.identities.items())
    assert Formed.from_dict(case["formed"]).to_dict() == case["formed"]


def test_mint_matches_the_shasum_vectors():
    for vector in load("mint")["vectors"]:
        assert mint_id(vector["namespace"], vector["seq"]) == vector["id"], vector


@pytest.mark.parametrize("name", CASES)
def test_fixture_is_independent_of_input_order(name):
    case = load(name)
    rng = random.Random(f"identity/{name}")
    for _ in range(25):
        assert run(case, rng).to_dict() == case["expected"]


def test_split_names_every_new_id_in_one_event():
    assignment = run(load("split"))
    splits = [event for event in assignment.events if event.kind == "split"]
    assert len(splits) == 1
    assert splits[0].id == assignment.ids["e001"]
    assert splits[0].into == assignment.minted == (assignment.ids["e002"], assignment.ids["e003"])
    assert not assignment.retired


def test_merge_names_the_absorbed_id_and_retires_it_to_the_survivor():
    case = load("merge")
    assignment = run(case)
    survivor = assignment.ids["e001"]
    absorbed = mint_id(NS, 2)
    merges = [event for event in assignment.events if event.kind == "merge"]
    assert [(event.id, event.absorbed) for event in merges] == [(survivor, (absorbed,))]
    assert dict(assignment.retired) == {absorbed: survivor}
    assert absorbed not in assignment.next_state.identities


def test_retired_ids_record_their_successors():
    assert dict(run(load("retire")).retired) == {mint_id(NS, 2): None}
    many = run(load("many-to-many"))
    assert dict(many.retired) == {mint_id(NS, 3): mint_id(NS, 2)}
    assert mint_id(NS, 2) in many.next_state.identities


def test_a_rebuild_ignores_the_engine_ids_a_continuation_trusts():
    anchored, rebuilt = run(load("anchored")), run(load("anchor-ignored-on-rebuild"))
    assert anchored.ids["e004"] == mint_id(NS, 1)
    assert rebuilt.ids["e004"] == mint_id(NS, 4)
    assert dict(rebuilt.retired) == {mint_id(NS, 1): None}


# -- the guards' reds -------------------------------------------------------------------------

def test_growth_and_shrink_fail_under_the_engines_jaccard_link(monkeypatch):
    """The fixtures can tell the overlap coefficient from Jaccard >= 0.3: under Jaccard the grown
    and the shrunk engram are both a retirement plus a birth."""
    monkeypatch.setattr(identity_module, "_linked",
                        lambda shared, a, b: Fraction(shared, a + b - shared) >= Fraction(3, 10))
    for name in ("growth", "shrink"):
        case = load(name)
        got = run(case).to_dict()
        assert got != case["expected"]
        assert [event["kind"] for event in got["events"]] == ["born", "retire"]
        assert got["retired"] == {mint_id(NS, 1): None}


def test_tie_break_fails_without_the_age_and_member_tie_breaks(monkeypatch):
    """Rank by the two ratios alone and the tie-break fixture is decided by arrival order: the
    shuffle check sees different answers for one input, and no answer is reliably the right one."""
    monkeypatch.setattr(identity_module, "_rank",
                        lambda shared, a, b, seq, key: (-Fraction(shared, a + b - shared),
                                                        -Fraction(shared, min(a, b))))
    case = load("tie-break")
    rng = random.Random("identity/naive")
    outcomes = {json.dumps(run(case, rng).to_dict(), sort_keys=True) for _ in range(25)}
    assert len(outcomes) > 1


def impurities(source: str) -> set:
    """What a module reaches beyond pure computation: any import outside the stdlib modules
    named here, any relative import, and the builtins that do I/O or run code."""
    allowed = {"__future__", "collections", "dataclasses", "fractions", "hashlib", "operator",
               "types", "typing"}
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names if alias.name.split(".")[0] not in allowed}
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in allowed:
                found.add("." * node.level + (node.module or ""))
        elif isinstance(node, ast.Name) and node.id in {"open", "print", "input", "eval", "exec",
                                                         "__import__"}:
            found.add(node.id)
    return found


def test_the_purity_check_sees_an_impure_module():
    assert impurities("import os\n") == {"os"}
    assert impurities("from .other import read\n") == {".other"}
    assert impurities("from example.storage import read\n") == {"example.storage"}
    assert impurities("from cognition.ng_engine.engram import EngramLedger\n") == {
        "cognition.ng_engine.engram"}
    assert impurities("x = open('f')\n") == {"open"}


def test_identity_is_pure():
    assert impurities(Path(identity_module.__file__).read_text(encoding="utf-8")) == set()


# -- properties over generated generations ----------------------------------------------------

def generation(rng: random.Random):
    """A previous generation and a fold that continues, splits, merges, drops and adds to it."""
    old_groups = [[f"n{g}.{i}" for i in range(rng.randint(1, 8))] for g in range(rng.randint(0, 7))]
    seqs = rng.sample(range(1, 40), len(old_groups))
    identities = {mint_id(NS, seq): Identity(seq, group, f"e{rng.randrange(1000):03d}x{n}")
                  for n, (seq, group) in enumerate(zip(seqs, old_groups))}
    state = IdentityState(NS, max(seqs, default=0) + rng.randint(1, 3), identities)
    width = rng.randint(1, 9)
    pool = [node for group in old_groups for node in group if rng.random() < 0.85]
    pool += [f"x{i}" for i in range(rng.randint(0, 10))]
    home = {node: g for g, group in enumerate(old_groups) for node in group}
    new_groups = {}
    for node in pool:
        label = home[node] % width if node in home and rng.random() < 0.7 else rng.randrange(width)
        new_groups.setdefault(label, []).append(node)
    old_engines = [identity.engine_id for identity in identities.values()]
    labels = rng.sample(old_engines, min(len(old_engines), len(new_groups) // 2))
    labels += [f"f{i:03d}" for i in range(len(new_groups) - len(labels))]
    rng.shuffle(labels)
    formed = Formed(dict(zip(labels, new_groups.values())))
    return state, formed, rng.random() < 0.5


def reorder(state: IdentityState, formed: Formed, rng: random.Random):
    return (IdentityState(state.namespace, state.next_seq, shuffled(dict(state.identities), rng)),
            Formed(shuffled({eid: rng.sample(sorted(m), len(m))
                             for eid, m in formed.engrams.items()}, rng)))


def test_generated_assignments_hold_their_invariants():
    rng = random.Random("identity/properties")
    for _ in range(400):
        state, formed, same_lineage = generation(rng)
        assignment = assign_identities(state, formed, same_lineage=same_lineage)
        out = assignment.to_dict()
        old, nxt = state.identities, assignment.next_state

        for _ in range(4):
            again = assign_identities(*reorder(state, formed, rng), same_lineage=same_lineage)
            assert again.to_dict() == out

        assert set(assignment.ids) == set(formed.engrams)
        assert len(set(assignment.ids.values())) == len(assignment.ids)
        assert set(nxt.identities) == set(assignment.ids.values())
        assert list(assignment.minted) == [pid for pid in sorted(
            nxt.identities, key=lambda pid: nxt.identities[pid].seq) if pid not in old]
        assert nxt.next_seq == state.next_seq + len(assignment.minted)
        assert all(pid == mint_id(NS, nxt.identities[pid].seq) for pid in assignment.minted)
        for pid in old:
            assert (pid in nxt.identities) != (pid in assignment.retired)
        for pid, successor in assignment.retired.items():
            assert pid in old and (successor is None or (successor in old
                                                         and successor in nxt.identities))

        born = [e.id for e in assignment.events if e.kind == "born"]
        into = [i for e in assignment.events if e.kind == "split" for i in e.into]
        assert sorted(born + into) == sorted(assignment.minted)
        for event in assignment.events:
            if event.kind == "merge":
                assert all(assignment.retired[pid] == event.id for pid in event.absorbed)
            if event.kind == "update":
                assert old[event.id].members != nxt.identities[event.id].members
        assert len({(e.kind, e.id) for e in assignment.events}) == len(assignment.events)

        nodes = {node for members in formed.engrams.values() for node in members}
        nodes |= {node for identity in old.values() for node in identity.members}
        text = json.dumps(out["events"])
        assert not any(json.dumps(node) in text for node in nodes), "an event carries a member"

        if not same_lineage:
            # Engine ids are labels: renaming them moves no public id between member sets.
            renamed = {eid: f"r{n}" for n, eid in enumerate(rng.sample(list(formed.engrams),
                                                                      len(formed.engrams)))}
            relabeled = assign_identities(state, Formed({renamed[eid]: members for eid, members
                                                         in formed.engrams.items()}),
                                          same_lineage=False)
            assert {renamed[eid]: pid for eid, pid in assignment.ids.items()} == dict(
                relabeled.ids)

        # Folding the same engrams again changes nothing, whichever way it is told.
        for lineage in (True, False):
            settled = assign_identities(nxt, formed, same_lineage=lineage)
            assert (settled.events, settled.minted, dict(settled.retired)) == ((), (), {})
            assert dict(settled.ids) == dict(assignment.ids) and settled.next_state == nxt


# -- the input contract -----------------------------------------------------------------------

@pytest.mark.parametrize("build", [
    lambda: IdentityState(NS, 2, {"a": Identity(1, {"n1"}), "b": Identity(1, {"n2"})}),
    lambda: IdentityState(NS, 1, {"a": Identity(1, {"n1"})}),
    lambda: IdentityState(NS, 3, {"a": Identity(1, {"n1"}, "e1"), "b": Identity(2, {"n2"}, "e1")}),
    lambda: IdentityState("", 1),
    lambda: Identity(1, set()),
    lambda: Identity(1, "n01"),
    lambda: Identity(True, {"n1"}),
    lambda: Identity(0, {"n1"}),
    lambda: Formed({"e1": []}),
    lambda: Formed({"": ["n1"]}),
    lambda: IdentityState.from_dict({"namespace": NS, "next_seq": 1, "identities": {},
                                     "extra": 1}),
    lambda: Identity.from_dict({"seq": 1, "members": ["n1"], "text": "a summary"}),
    lambda: mint_id(NS, 0),
    lambda: assign_identities(IdentityState(NS), Formed(), same_lineage=1),
])
def test_malformed_input_is_refused(build):
    with pytest.raises(ValueError):
        build()


def test_same_lineage_is_keyword_only():
    with pytest.raises(TypeError):
        assign_identities(IdentityState(NS), Formed(), True)


def test_a_state_minted_elsewhere_cannot_collide_silently():
    """An id the state holds under another seq is refused, not handed out twice."""
    state = IdentityState(NS, 2, {mint_id(NS, 2): Identity(1, {"n1"})})
    with pytest.raises(ValueError, match="not minted in namespace"):
        assign_identities(state, Formed({"e1": ["n9"]}), same_lineage=False)
