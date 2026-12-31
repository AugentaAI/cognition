"""Admission filter: keep transcript small-talk out of the engram space (quality.py)."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from cognition.ng_engine.contract import ExpNode
from cognition.ng_engine import quality


def test_admissible_rejects_chit_chat_and_boilerplate():
    # The default lexical gate targets fragments and filler-dominated replies.
    junk = ["Blue skies.", "Well, whatever, dude.",
            "Hi!", "Thanks so much.", "yeah ok cool haha"]
    for t in junk:
        assert not quality.admissible_experience(t), t


def test_admissible_keeps_domain_facts_and_agent_notes():
    keep = [
        "Cancel uncollected reservations at the end of the day.",
        "The library sends an email when a reserved book arrives.",
        "I verified the book was available before updating the catalog.",
        "The checkout desk accepts new membership applications.",
    ]
    for t in keep:
        assert quality.admissible_experience(t), t


def test_experiential_value_orders_junk_below_signal():
    assert quality.experiential_value("yeah man haha cool whatever") < \
           quality.experiential_value("Cancellations require verifying order status before a refund.")


def _node(i, text):
    return ExpNode(node_id=f"n{i}", text=text, timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                   embedding=np.ones(4))


def test_filter_experiences_drops_lexical_keeps_domain():
    nodes = [
        _node(0, "Blue skies."),                              # <3 content tokens -> trivial
        _node(1, "yeah ok cool thanks haha"),                      # filler-dominated
        _node(2, "Cancel uncollected reservations at the end of the day."),
        _node(3, "The library sends an email when a reserved book arrives."),
    ]
    kept, report = quality.filter_experiences(nodes)
    kept_ids = {n.node_id for n in kept}
    assert kept_ids == {"n2", "n3"}
    assert report["dropped_lexical"] == 2 and report["dropped_offcorpus"] == 0   # DF gate off by default
    assert report["kept"] == 2


def test_offcorpus_gate_is_opt_in():
    """min_relevance=0.0 (default) means the DF gate never fires; raising it can drop one-off text."""
    nodes = [_node(i, "library reservation return renewal book catalog") for i in range(4)]
    nodes.append(_node(99, "quixotic zephyr borogove"))                 # tokens recur nowhere
    kept_default, rep_default = quality.filter_experiences(nodes)
    assert rep_default["dropped_offcorpus"] == 0                        # off by default
    kept_on, rep_on = quality.filter_experiences(nodes, min_relevance=0.5)
    assert rep_on["dropped_offcorpus"] >= 1                             # opt-in gate fires
