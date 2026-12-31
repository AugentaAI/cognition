"""NG contradiction detection: flag conflicting engrams instead of silently averaging them."""
from datetime import datetime, timezone

from cognition.ng_engine.contract import ExpNode
from cognition.ng_engine.embedders import DeterministicEmbedder
from cognition.ng_engine.pipeline import NGConfig, replay
from cognition.ng_engine.quality import contradiction, split_contradiction

EMB = DeterministicEmbedder(128)
T = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_near_even_polarity_split_flags_contradiction():
    text = {"m0": "the refund includes the shipping fee for the customer",
            "m1": "the refund includes shipping and is issued in full to the customer",
            "m2": "the refund does not include the shipping fee for the customer",
            "m3": "shipping is never refunded and the fee is not issued to the customer"}
    flag, reason = contradiction(list(text), text)          # 2 affirm vs 2 negate — even split
    assert flag and "polarity" in reason


def test_policy_with_conditionals_not_over_flagged():
    # a policy naturally full of negations/conditionals must NOT be called contradictory
    text = {f"m{i}": t for i, t in enumerate([
        "confirm the damage evidence then apologize and offer the customer a refund",
        "if the evidence does not confirm the damage do not issue the refund",
        "the refund covers the item cost together with the original shipping fee",
        "escalate to a human when the order value exceeds the automated limit",
        "always attach the packing slip photo to the resolution ticket",
        "route wrong item cases to the reshipment path with a prepaid label"])}
    flag, _ = contradiction(list(text), text)               # 1/6 negated — a policy, not a conflict
    assert not flag


def test_terminal_conflict_flags_contradiction():
    text = {"m0": "deploy the service via the migration", "m1": "deploy the service via the migration"}
    terminal = {"m0": "resolved", "m1": "failed"}
    flag, reason = contradiction(["m0", "m1"], text, terminal_of=terminal)
    assert flag and "terminal" in reason


def test_agreeing_members_not_flagged():
    text = {f"m{i}": "renew the library book and send a reminder" for i in range(4)}
    flag, _ = contradiction(list(text), text)
    assert not flag


def test_pipeline_stamps_contradiction_flag():
    # a membrane that fuses "always refund shipping" with "never refund shipping" (shared vocab so
    # they bond) should be flagged when detect_contradictions is on.
    # shared anchor (refund shipping fee order) so they bond into one basin; distinct filler so
    # they are admitted as sparks (not collapsed to droplets); opposite polarity across the two sets.
    pos = ["the refund always includes the shipping fee for domestic ground customer orders",
           "refund includes the shipping fee confirmed for expedited priority parcel orders",
           "customer order refund includes the shipping fee always for international freight"]
    neg = ["the refund never includes the shipping fee for local pickup only customer orders",
           "do not include the shipping fee in the refund for wholesale bulk customer orders"]
    nodes = []
    for i, t in enumerate(pos + neg):
        nodes.append(ExpNode(node_id=f"r{i}", text=t, timestamp=T, embedding=EMB.embed(t),
                             frame={"modality": "doc", "class": "semantic"}))
    st = replay(nodes, [], T, NGConfig(k=4, kmax=8, min_membrane_size=2,
                                         detect_contradictions=True))
    living = [e for e in st.engrams() if e.status != "forgotten"]
    assert living and any(e.contradiction for e in living)      # the fused basin is flagged


def test_split_contradiction_by_terminal_then_polarity():
    text = {"m0": "deploy the service via the migration", "m1": "deploy the service via the migration",
            "m2": "deploy the service via the migration"}
    terminal = {"m0": "resolved", "m1": "failed", "m2": "resolved"}
    groups, basis = split_contradiction(list(text), text, terminal_of=terminal)
    assert basis == "terminal" and sorted(groups[0]) == ["m0", "m2"] and groups[1] == ["m1"]

    ptext = {"m0": "refund includes the shipping fee", "m1": "refund includes the shipping fee",
             "m2": "refund does not include the shipping fee", "m3": "shipping is never refunded"}
    groups, basis = split_contradiction(list(ptext), ptext)
    assert basis == "polarity" and set(groups[0]) == {"m0", "m1"} and set(groups[1]) == {"m2", "m3"}


def test_split_returns_empty_when_not_splittable():
    text = {"m0": "refund includes shipping", "m1": "refund includes shipping fee"}
    assert split_contradiction(list(text), text) == ([], "")


def test_pipeline_stores_contradiction_split():
    pos = ["the refund always includes the shipping fee for domestic ground customer orders",
           "refund includes the shipping fee confirmed for expedited priority parcel orders",
           "customer order refund includes the shipping fee always for international freight"]
    neg = ["the refund never includes the shipping fee for local pickup only customer orders",
           "do not include the shipping fee in the refund for wholesale bulk customer orders"]
    nodes = [ExpNode(node_id=f"r{i}", text=t, timestamp=T, embedding=EMB.embed(t),
                     frame={"modality": "doc", "class": "semantic"})
             for i, t in enumerate(pos + neg)]
    st = replay(nodes, [], T, NGConfig(k=4, kmax=8, min_membrane_size=2,
                                         detect_contradictions=True, split_contradictions=True))
    flagged = [e for e in st.engrams() if e.contradiction]
    assert flagged and any(len(e.contradiction_split) == 2 for e in flagged)


def test_contradiction_off_by_default():
    nodes = [ExpNode(node_id=f"n{i}", text=t, timestamp=T, embedding=EMB.embed(t),
                     frame={"modality": "doc"})
             for i, t in enumerate(["never refund the shipping fee for the order",
                                    "always refund the shipping fee for the order",
                                    "refund the shipping fee for the order in full"])]
    st = replay(nodes, [], T, NGConfig(k=3, kmax=8, min_membrane_size=2))
    assert all(not e.contradiction for e in st.engrams())       # flag stays False unless enabled
