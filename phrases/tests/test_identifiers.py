"""Check identifier patterns and near misses in synthetic claims."""
from __future__ import annotations

import time

import pytest

from phrase_helpers import values


@pytest.mark.parametrize("text, expected", [
    ("Filed DEMO-12 for the demo.", ["ticket:demo-12"]),
    ("Linked to DEMO-20 and DEMO-21.", ["ticket:demo-20", "ticket:demo-21"]),
    ("GH-42 tracks the recipe change.", ["gh:42"]),
    ("Merged PR #28 after review.", ["gh:28"]),
    ("See pull request 24 for the recipe.", ["gh:24"]),
    ("Closed issue #12 as a duplicate.", ["gh:12"]),
    ("The new index in #57 links recipes to their authors.", ["gh:57"]),
    ("Pinned to abcdef12 on the branch.", ["sha:abcdef12"]),
    ("Run id 8c75c557-ad33-4b62-9f1e-0123456789ab failed.", ["uuid:8c75c557-ad33-4b62-9f1e-0123456789ab"]),
    ("The bibliography includes arXiv 2604.12948.", ["arxiv:2604.12948"]),
    ("Released v1.6.1 with sync.", ["ver:1.6.1"]),
    ("Bumped from 0.12.1 to 0.13.0.", ["ver:0.12.1", "ver:0.13.0"]),
    ("Created branch 'demo/demo-13-sorting' from main.",
     ["branch:demo/demo-13-sorting", "branch:main"]),
    ("The Build docs workflow passed on main.", ["branch:main"]),
    ("Set NODE_USE_ENV_PROXY=1 before the call.", ["sym:node_use_env_proxy"]),
    ("The min_semantic floor is dead.", ["sym:min_semantic"]),
    ("bookTitleFromKey lacks a null guard.", ["sym:booktitlefromkey"]),
    ("LibraryWorkflow passes LibraryEventV2 along.", ["sym:libraryworkflow", "sym:libraryeventv2"]),
    ("It calls scrub() before shipping.", ["sym:scrub"]),
    ("Implemented `refundSnapshot` today.", ["sym:refundsnapshot"]),
    ("Imported cognition.ng_fold.identity directly.", ["sym:cognition.ng_fold.identity"]),
    # rule-v2
    ("DemoBook reviewed TeaShop yesterday.", ["name:demobook", "name:teashop"]),
    ("PostToolUse runs ExpiredRequestIds checks.", ["sym:posttooluse", "sym:expiredrequestids"]),
    ("Uses an AbortSignal timeout.", ["sym:abortsignal"]),
    ("Selected the example-team workspace.", ["workspace:example-team"]),
    ("The example Workspace demo-reading-club.", ["workspace:demo-reading-club"]),
    ("Connected to ws-abcdef123456 in the example.", ["workspace:ws-abcdef123456"]),
    ("Refuses when book.itemId disagrees.", ["sym:book.itemid"]),
    ("Renderer v4 removes ids.", ["ver:4"]),
    ("Terminated with ECONNRESET.", ["sym:econnreset"]),
    ("PR 27 sets the limit.", ["gh:27"]),
])
def test_identifier_shapes(text, expected):
    assert values(text, phrase_type="identifier") == expected


@pytest.mark.parametrize("text", [
    "Encoded the body as UTF-8 and hashed it with SHA-256.",   # standards, not tickets
    "PR 2 is stacked on PR 1.",                                 # stack positions, not GitHub numbers
    "Ranked #1 among the arms.",                                # a rank
    "The deadbeef sentinel and 1638 rows.",                     # hex needs a digit AND a letter
    "Focus on main ideas first.",                               # "main" modifies a noun here
    "e.g. the usual case.",
    "The branch and the tag diverged.",                         # "branch and" is prose
    "The kNN build hits the limit.",                            # an abbreviation
    "Retrieved from arXiv abstracts.",                          # a name, not code
    "A read-only workspace for review.",                        # an adjective, not a slug
])
def test_near_misses_are_not_identifiers(text):
    assert values(text, phrase_type="identifier") == []


def test_numbers_with_close_digits_stay_distinct():
    """Embeddings blur #28 with #82; exact identifiers must not."""
    assert values("Compare #28 with #82.") == ["gh:28", "gh:82"]


def test_a_tracker_key_inside_a_branch_name_does_not_split_it():
    assert values("Pushed branch DEMO/DEMO-13-sort upstream.") == ["branch:DEMO/DEMO-13-sort"]


def test_a_long_mixed_case_blob_does_not_backtrack():
    """Claim text is tenant-controlled. Under the old PascalCase pattern this input took about
    2^40 steps (k=22 already took a quarter of a second); it must stay linear."""
    blob = "A0A" + "0A" * 40 + "_"
    started = time.perf_counter()
    values(f"The payload was {blob} in the log.", phrase_type="identifier")
    assert time.perf_counter() - started < 1.0
