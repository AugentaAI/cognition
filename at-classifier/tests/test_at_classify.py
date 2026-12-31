"""The posterior classifier: normalized distribution over the four t-classes, structural
typing for agent trajectories, surface-cue routing, and determinism/entropy bounds."""
from cognition.at_classifier import (CLASSES, argmax, class_posterior, entropy, to_posterior,
                                     trajectory_class)


# --------------------------------------------------------------- posterior classifier
def test_posterior_is_normalized_distribution_over_the_four_classes():
    p = class_posterior("the list endpoint paginates results using a cursor token", {"modality": "doc"})
    assert set(p) == set(CLASSES)
    assert abs(sum(p.values()) - 1.0) < 1e-9
    assert all(v >= 0 for v in p.values())


def test_tool_node_is_procedural_by_structure_not_cues():
    # no imperative verb in the text; structure (role=tool + tools) must still say procedural
    frame = {"modality": "agent-trajectory", "role": "tool", "tools": ["search_messages"]}
    p = class_posterior("search_messages with the subject filter for the mailbox", frame)
    assert argmax(p) == "procedural"


def test_user_question_leans_semantic_and_planning_leans_prospective():
    q = class_posterior("How does the order-edit invoice flow work?",
                        {"modality": "agent-trajectory", "role": "user"})
    assert q["semantic"] >= q["procedural"]
    plan = class_posterior("Going forward we will hold the shipment until the balance is paid",
                           {"modality": "agent-trajectory", "role": "assistant"})
    assert argmax(plan) == "prospective"


def test_debug_and_reflection_cues_map_to_expected_classes():
    assert trajectory_class("the build failed with a traceback in the middleware", {}) == "debugging"
    assert trajectory_class("in retrospect we should have re-checked the catalog first", {}) == "reflection"
    assert trajectory_class("run the migration then push the image",
                            {"modality": "doc"}) == "procedural"


def test_posterior_is_deterministic_and_entropy_bounds():
    a = class_posterior("deploy the service after the database migration", {"modality": "doc"})
    b = class_posterior("deploy the service after the database migration", {"modality": "doc"})
    assert a == b
    assert 0.0 <= entropy(a) <= 2.0 + 1e-9
    assert entropy(to_posterior("procedural")) == 0.0        # one-hot => zero entropy
