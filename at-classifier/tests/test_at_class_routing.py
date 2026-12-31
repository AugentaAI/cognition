"""Class routing: declarative procedures/policies must type as 'procedural', not default to
'semantic', while facts / anecdotes / forward commitments keep their class."""
from __future__ import annotations

from cognition import at_classifier as classify


def _c(text, modality="doc"):
    return classify.argmax(classify.class_posterior(text, {"modality": modality}))


def test_declarative_sops_route_procedural():
    sops = [
        "Local pickup orders require verifying the pickup person before release.",
        "Refund original shipping only for pre-shipment cancellations or confirmed carrier loss.",
        "Cancellations require verifying the order status before issuing a refund.",
        "For address changes, update the order in the catalog and re-validate the label.",
        "Gift notes are added to orders via the order form.",
        "When an order is on hold, verify the address before releasing it.",
        "Rotate both sets of credentials after testing and store them in the Keychain.",
    ]
    got = [_c(s) for s in sops]
    assert sum(g == "procedural" for g in got) >= 6, list(zip(got, sops))


def test_facts_and_anecdotes_stay_semantic():
    sem = [
        "Alice is our lead on customer service.",
        "A catalog API exists.",
        "The library is near the park.",
        "They are learning Spanish in Mexico.",
        "Bob is a relatively new player in the game.",
    ]
    assert all(_c(s) == "semantic" for s in sem), [(_c(s), s) for s in sem]


def test_forward_commitment_stays_prospective_even_with_action_verb():
    # a planned future action ("we will hold …") is prospective, not a standing procedure
    assert _c("Going forward we will hold the shipment until the balance is paid",
              modality="agent-trajectory") == "prospective"
