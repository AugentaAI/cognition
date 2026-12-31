"""Locations: paths with their ``file:`` alias, URLs with their ``host:``, environments,
namespaces and services."""
from __future__ import annotations

import pytest

from phrase_helpers import values


@pytest.mark.parametrize("text, expected", [
    ("Edited src/prior/component.mjs today.", ["file:component.mjs", "path:src/prior/component.mjs"]),
    ("Updated operations.md and CLAUDE.md.",
     ["file:operations.md", "path:operations.md", "file:claude.md", "path:CLAUDE.md"]),
    ("Wrote the token to ~/.gh-token.", ["path:~/.gh-token"]),
    ("Ignored by .demo/config.json in the worktree.",
     ["file:config.json", "path:.demo/config.json"]),
    ("Changed ./deploy/charts/demo/values-dev.yaml.",
     ["file:values-dev.yaml", "path:deploy/charts/demo/values-dev.yaml"]),
    ("Read apps/books-api/ for context.", ["path:apps/books-api"]),
    ("Docs at https://docs.example.org/models.md?x=1#y.",
     ["host:docs.example.org", "url:docs.example.org/models.md"]),
    ("The endpoint catalog.api.example.org answered.",
     ["host:catalog.api.example.org"]),
    ("The gateway on 127.0.0.1:30080 is k3d.", ["host:127.0.0.1"]),
    ("Promoted to production after staging passed.", ["env:prod", "env:staging"]),
    ("No pods were active in the demo namespace.", ["ns:demo"]),
    ("books-api and orders-api both restarted.", ["service:books-api", "service:orders-api"]),
    # rule-v2
    ("The README in the results directory.", ["file:readme", "path:README"]),
    ("It hits the book-sync pod's limit.", ["service:book-sync"]),
    ("Probes restarted demo-task-server-2.", ["service:demo-task-server-2"]),
    ("Added files in demo-engine kernel.", ["service:demo-engine"]),
])
def test_location_shapes(text, expected):
    assert values(text, phrase_type="location") == expected


@pytest.mark.parametrize("text", [
    "Use and/or as needed.",
    "The Apples/Pears cluster moved.",
    "Compared Red/Blue/Green slices.",   # a list, not a path
    "Built with Node.js and Next.js.",            # products, not files
    "The product team shipped it.",               # "prod" only as a word
    "Filed issues before staging the report.",    # the verb
    "Identifies useless/redundant/expired steps.",  # a list of words
    "Run gh api repos/<o>/<r>/actions/jobs/<id> once.",  # a template, not /actions/jobs
    "Billed on the ad-hoc deployment.",           # an adjective, not a service
])
def test_near_misses_are_not_locations(text):
    assert values(text, phrase_type="location") == []


def test_a_url_owns_its_path_and_host_so_neither_is_found_twice():
    assert values("Read https://example.org/demo/books/blob/main/README.md now.") == [
        "host:example.org", "url:example.org/demo/books/blob/main/README.md"]
