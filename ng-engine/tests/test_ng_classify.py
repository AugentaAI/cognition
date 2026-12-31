"""Posterior aggregation, label propagation and deterministic composed synthesis."""
from datetime import datetime, timedelta, timezone

import pytest

from cognition.at_classifier import class_posterior
from cognition.ng_engine.synthesize import compose_summary, is_trivial
from cognition.ng_engine.contract import ExpNode
from cognition.ng_engine.embedders import DeterministicEmbedder
from cognition.ng_engine.pipeline import NGConfig, replay

EMB = DeterministicEmbedder(128)
T0 = datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc)


# --------------------------------------------------------------- composed synthesis
def test_compose_summary_skips_trivial_core_and_uses_informative_members():
    text_of = {
        "n0": "Hi there!",                                    # trivial greeting (would be a bad medoid)
        "n1": "Keep the library hold active until the reader collects the book at the desk.",
        "n2": "The catalog lists available copies and the branches where they can be collected.",
    }
    # core is the trivial node — the composer must NOT let it headline the memory
    summary = compose_summary(["n0", "n1", "n2"], core_id="n0", text_of=text_of,
                              weight_of={"n1": 2.0}, k=2)
    assert "Hi there" not in summary
    assert "library hold" in summary
    assert is_trivial("Hi there!") and not is_trivial(text_of["n1"])


def test_compose_summary_falls_back_when_all_trivial():
    text_of = {"n0": "ok", "n1": "thanks"}
    summary = compose_summary(["n0", "n1"], core_id="n0", text_of=text_of)
    assert summary in ("ok", "thanks")                        # never empty; degrades gracefully


# --------------------------------------------------------------- posterior typing + propagation
# distinct imperative steps that share enough vocabulary to bond into one workflow membrane
# (but are novel enough to be admitted as sparks, not collapsed into droplets)
_STEPS = [
    "run the database migration on the staging service",
    "build and push the container image to the registry",
    "check the service health after the rollout completes",
    "verify the migration applied to the service cleanly",
    "update the deployment to the new container image",
    "configure the registry credentials for the service push",
]


def _procedural_docs(label=None):
    frame = {"modality": "doc"} if label is None else {"modality": "doc", "class": label}
    return [ExpNode(node_id=f"p{i}", text=s, timestamp=T0 + timedelta(hours=i),
                    embedding=EMB.embed(s), frame=dict(frame))
            for i, s in enumerate(_STEPS)]


def _living_classes(state):
    return {e.memory_class for e in state.engrams() if e.status != "forgotten"}


def test_posterior_typing_recovers_procedural_that_majority_vote_misses():
    # nodes carry NO class (the vote reads them as 'semantic'), but their TEXT is imperative.
    nodes = _procedural_docs()
    t_now = T0 + timedelta(days=1)
    base = replay(nodes, [], t_now, NGConfig(k=3, kmax=8, min_membrane_size=2))
    typed = replay(nodes, [], t_now, NGConfig(k=3, kmax=8, min_membrane_size=2,
                                                posterior_typing=True))
    assert _living_classes(base) == {"semantic"}              # majority vote: the default class
    assert "procedural" in _living_classes(typed)             # recovered from structure/cues


def test_posterior_typing_keeps_a_label_the_node_carries():
    """`frame.class` is the extraction model's label and the node's only class field.
    The rule-based classifier would call these steps procedural, but it never overrides a class
    that is present, so posterior typing keeps the label."""
    nodes = _procedural_docs("semantic")
    typed = replay(nodes, [], T0 + timedelta(days=1),
                   NGConfig(k=3, kmax=8, min_membrane_size=2, posterior_typing=True))
    assert _living_classes(typed) == {"semantic"}


#: The imperative steps are labelled `semantic`, which the rule-based classifier would call
#: procedural: parity has to hold where the label and the classifier disagree.
_LABELLED = [
    (s, "semantic") for s in _STEPS
] + [
    ("the staging cluster runs three nodes in the eastern region", "semantic"),
    ("the registry keeps every image tag for ninety days", "semantic"),
    ("the service owns its database and nothing else writes to it", "semantic"),
    ("yesterday the rollout stalled for an hour on a missing secret", "episodic"),
    ("last week the migration was rolled back after the health check failed", "episodic"),
    ("tomorrow we will print a fresh copy of the catalog", "prospective"),
]


def _labelled_nodes(*, legacy: bool):
    """The same nodes twice: with `class` alone, or with
    the retired one-hot `class_posterior` and `provenance.atc_prior` beside it."""
    nodes = []
    for i, (text, cls) in enumerate(_LABELLED):
        frame = {"modality": "agent-trajectory", "role": "assistant", "class": cls}
        if legacy:
            frame["class_posterior"] = {c: (1.0 if c == cls else 0.0)
                                        for c in ("semantic", "procedural", "episodic", "prospective")}
            frame["provenance"] = {"atc_prior": "semantic"}
        nodes.append(ExpNode(node_id=f"n{i}", text=text, timestamp=T0 + timedelta(hours=i),
                             embedding=EMB.embed(text), frame=frame))
    return nodes


@pytest.mark.parametrize("flags", [
    {},
    {"posterior_typing": True},
    {"posterior_typing": True, "class_propagation_iters": 2},
], ids=["majority-vote", "posterior-typing", "label-propagation"])
def test_a_class_only_node_types_engrams_as_the_retired_posterior_did(flags):
    """A fold over nodes that carry only `class` gives every engram the
    `memory_class` the same nodes got with the one-hot posterior beside it."""
    t_now = T0 + timedelta(days=1)
    cfg = NGConfig(k=3, kmax=8, min_membrane_size=2, **flags)
    legacy = replay(_labelled_nodes(legacy=True), [], t_now, cfg)
    class_only = replay(_labelled_nodes(legacy=False), [], t_now, cfg)
    by_id = lambda state: {e.engram_id: (e.memory_class, e.status) for e in state.engrams()}
    assert by_id(class_only) == by_id(legacy)
    assert len(by_id(legacy)) > 1


def test_no_reader_runs_the_classifier_when_a_class_is_present(monkeypatch):
    """Every class reader in the fold (SRIT admission, posterior typing, the procedural-core skill
    test) takes `frame.class` when it is there. The classifier is the fallback for a node with no
    class at all, and reaching it here would let a rule-based guess override the model's label."""
    from cognition.ng_engine import pipeline

    def no_classifier(*_args, **_kwargs):
        raise AssertionError("the rule-based classifier ran on a node that carries a class")

    monkeypatch.setattr(pipeline._classify, "class_posterior", no_classifier)
    nodes, t_now = _labelled_nodes(legacy=False), T0 + timedelta(days=1)

    # Two folds, because SRIT merges these arrivals into droplets and leaves nothing to type.
    srit = replay(nodes, [], t_now, NGConfig(k=3, kmax=8, min_membrane_size=2,
                                             admission_gate="srit"))
    assert "droplet" in {p.decision for p in srit.chronicle.by_stage("novelty")}

    typed = replay(nodes, [], t_now, NGConfig(k=3, kmax=8, min_membrane_size=2,
                                              posterior_typing=True, class_propagation_iters=1,
                                              evolve_skills_roles=True,
                                              skills_from_procedural_core=True))
    assert typed.engrams()


def test_the_class_vector_prefers_a_stamped_posterior_then_the_class():
    from cognition.ng_engine.pipeline import _class_label_of, _class_posterior_of

    soft = {"semantic": 0.2, "procedural": 0.7, "episodic": 0.1, "prospective": 0.0}
    stamped = ExpNode("a", "run the migration", T0, frame={"class": "procedural",
                                                           "class_posterior": soft})
    labelled = ExpNode("b", "run the migration", T0, frame={"class": "episodic"})
    bare = ExpNode("c", "run the migration then push the image", T0,
                   frame={"modality": "agent-trajectory", "role": "assistant"})
    assert _class_posterior_of(stamped) == soft               # preserve legacy soft vectors
    assert _class_posterior_of(labelled) == {"semantic": 0.0, "procedural": 0.0,
                                             "episodic": 1.0, "prospective": 0.0}
    assert _class_label_of(labelled) == "episodic"
    assert _class_posterior_of(bare) == class_posterior(bare.text, bare.frame)


def test_label_propagation_runs_and_is_deterministic():
    nodes = _procedural_docs()
    t_now = T0 + timedelta(days=1)
    cfg = NGConfig(k=3, kmax=8, min_membrane_size=2, posterior_typing=True,
                     class_propagation_iters=3, class_propagation_alpha=0.6)
    a = replay(nodes, [], t_now, cfg)
    b = replay(nodes, [], t_now, cfg)
    ca = {e.engram_id: e.memory_class for e in a.engrams()}
    cb = {e.engram_id: e.memory_class for e in b.engrams()}
    assert ca == cb                                           # deterministic


def test_bad_propagation_params_rejected():
    with pytest.raises(ValueError):
        NGConfig(class_propagation_iters=-1)
    with pytest.raises(ValueError):
        NGConfig(class_propagation_alpha=1.5)
