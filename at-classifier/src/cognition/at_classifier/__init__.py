"""``cognition.at_classifier`` — the AT (agent-trajectory) classifier.

A pure, deterministic, stdlib-only posterior over the four t-classes
``(semantic, procedural, episodic, prospective)``. See ``classify`` for the contract.

``CLASSES`` is re-exported at package level on purpose: callers reach the classifier
through a module alias and calls ``_classify.CLASSES``, so it must resolve here.
"""
from .classify import (CLASSES, TRAJECTORY_TO_TCLASS, argmax, class_posterior, entropy,
                       to_posterior, trajectory_class)

__all__ = [
    "CLASSES",
    "TRAJECTORY_TO_TCLASS",
    "argmax",
    "class_posterior",
    "entropy",
    "to_posterior",
    "trajectory_class",
]
