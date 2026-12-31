"""Quantities: dimension, canonical value and unit."""
from __future__ import annotations

import pytest

from cognition.phrases import annotate_rule


def _quantities(text):
    return [(p.value_norm, round(p.num_value, 6), p.unit)
            for p in annotate_rule(text) if p.type == "quantity"]


@pytest.mark.parametrize("text, expected", [
    ("p50 is 250 ms.", [("qty:duration", 0.25, "s")]),
    ("Sorting went from 28.6 s to 3.5 s.", [("qty:duration", 28.6, "s"), ("qty:duration", 3.5, "s")]),
    ("Retries for 15 minutes.", [("qty:duration", 900.0, "s")]),
    ("The job is 59s on main.", [("qty:duration", 59.0, "s")]),
    ("Requests 2Gi; schedulers held 1.5 GiB.",
     [("qty:bytes", 2 * 2**30, "B"), ("qty:bytes", 1.5 * 2**30, "B")]),
    ("Memory drops from 3.4 GB.", [("qty:bytes", 3.4e9, "B")]),
    ("A 1.5k tokens prompt.", [("qty:tokens", 1500.0, "token")]),
    ("Fill 32k tokens.", [("qty:tokens", 32000.0, "token")]),
    ("Purity is 92% now.", [("qty:percent", 92.0, "%")]),
    ("Improves by +4.7 pp.", [("qty:pp", 4.7, "pp")]),
    ("Claims 60-90% savings.", [("qty:percent", 60.0, "%")]),
    ("Costs $2.00 per million tokens.", [("qty:usd", 2.0, "USD")]),
    ("About $0.0003 per book.", [("qty:usd", 0.0003, "USD")]),
    ("A 3x speed-up.", [("qty:ratio", 3.0, "x")]),
    ("Computes only the 1,638 new rows.", [("qty:count:row", 1638.0, "row")]),
    ("A diff with 7 changed files and 304 insertions.",
     [("qty:count:file", 7.0, "file"), ("qty:count:insertion", 304.0, "insertion")]),
    ("All gates passed (51 passed, 0 failed).",
     [("qty:count:passed", 51.0, "passed"), ("qty:count:failed", 0.0, "failed")]),
    ("At 32k nodes the fold slows.", [("qty:count:node", 32000.0, "node")]),
    ("Retried 3 times.", [("qty:count:time", 3.0, "time")]),
    ("Six of 14 custom tests flaked.", [("qty:count:test", 14.0, "test")]),
    ("Covers 12 libraries.", [("qty:count:library", 12.0, "library")]),
    # rule-v2: counts spelled out, hyphenated modifiers, sample sizes
    ("Searched two repos.", [("qty:count:repo", 2.0, "repo")]),
    ("Two ng-fold tests failed.", [("qty:count:test", 2.0, "test")]),
    ("Listed three planned changes.", [("qty:count:change", 3.0, "change")]),
    ("A 30-second timeout.", [("qty:duration", 30.0, "s")]),
    ("Uses 8,192-token batches.", [("qty:tokens", 8192.0, "token")]),
    ("The 861-node tree was sorted.", [("qty:count:node", 861.0, "node")]),
    ("Not significant at n=12.", [("qty:count:sample", 12.0, "sample")]),
])
def test_quantity_shapes(text, expected):
    assert _quantities(text) == expected


@pytest.mark.parametrize("text", [
    "The score was 0.747 at fixed-k.",          # no unit
    "ExampleModel 480B raw beats it.",           # parameters, not bytes
    "Set NODE_USE_ENV_PROXY=1 and trusts the CA store.",
    "The option 2 algebra holds exactly.",
    "Using fp32 and k3d.",
    "Pinned sample-lib 0.8.6 today.",             # a version
    "Measured on 2026-10-03.",                  # a date
    "PR 27 sets the limit.",                     # the PR number, not "27 sets"
    "One final check remained.",                # "one" is an article far more often
    "Two of them ran.",                         # no counted noun
    "A 3-fold cross-validation.",               # a multiplier, not a count
    "Filed DEMO-13-sort today.",                # part of an identifier
])
def test_near_misses_are_not_quantities(text):
    assert _quantities(text) == []
