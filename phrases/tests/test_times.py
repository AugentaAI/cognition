"""Time expressions: labels, intervals and the anchor. The anchor is Friday 2026-10-09 15:30 UTC."""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from cognition.phrases import annotate_rule
from phrase_helpers import ANCHOR, values


def _interval(text, anchor=ANCHOR):
    (p,) = [p for p in annotate_rule(text, anchor) if p.type == "time"]
    return p.value_norm, p.t_from.strftime("%Y-%m-%dT%H:%M"), p.t_to.strftime("%Y-%m-%dT%H:%M")


@pytest.mark.parametrize("text, label, start, end", [
    ("Measured on 2026-10-03 in dev.", "time:2026-10-03", "2026-10-03T00:00", "2026-10-04T00:00"),
    ("Logged at 2026-10-03T14:03:11Z.", "time:2026-10-03T14:03Z", "2026-10-03T14:03", "2026-10-03T14:04"),
    ("Logged at 2026-10-03T16:03+02:00.", "time:2026-10-03T14:03Z", "2026-10-03T14:03", "2026-10-03T14:04"),
    ("In the window 2026-09-14 to 2026-09-28 it shipped.", "time:2026-09-14/2026-09-28",
     "2026-09-14T00:00", "2026-09-29T00:00"),
    ("Between 2026-09-14 and 2026-09-20 nothing ran.", "time:2026-09-14/2026-09-20",
     "2026-09-14T00:00", "2026-09-21T00:00"),
    ("Released October 3, 2026 to everyone.", "time:2026-10-03", "2026-10-03T00:00", "2026-10-04T00:00"),
    ("Released 3 October 2026 to everyone.", "time:2026-10-03", "2026-10-03T00:00", "2026-10-04T00:00"),
    ("Released Oct 3 to everyone.", "time:2026-10-03", "2026-10-03T00:00", "2026-10-04T00:00"),
    ("Ran Sept 28-30 without a fold.", "time:2026-09-28/2026-09-30", "2026-09-28T00:00", "2026-10-01T00:00"),
    ("Planned for September 2026.", "time:2026-09", "2026-09-01T00:00", "2026-10-01T00:00"),
    ("Shipped in September after review.", "time:2026-09", "2026-09-01T00:00", "2026-10-01T00:00"),
    ("Targeted for Q4 2026.", "time:2026-Q4", "2026-10-01T00:00", "2027-01-01T00:00"),
    ("Founded in 2024 by two people.", "time:2024", "2024-01-01T00:00", "2025-01-01T00:00"),
    ("It broke yesterday.", "time:2026-10-08", "2026-10-08T00:00", "2026-10-09T00:00"),
    ("It broke today.", "time:2026-10-09", "2026-10-09T00:00", "2026-10-10T00:00"),
    ("It broke last week.", "time:2026-W40", "2026-09-28T00:00", "2026-10-05T00:00"),
    ("It broke last month.", "time:2026-09", "2026-09-01T00:00", "2026-10-01T00:00"),
    ("It broke 3 days ago.", "time:2026-10-06", "2026-10-06T00:00", "2026-10-07T00:00"),
    ("It broke two weeks ago.", "time:2026-09-25", "2026-09-25T00:00", "2026-09-26T00:00"),
    ("It broke on Monday.", "time:2026-10-05", "2026-10-05T00:00", "2026-10-06T00:00"),
    ("Nothing landed since 2026-09-28.", "time:2026-09-28/2026-10-09", "2026-09-28T00:00",
     "2026-10-10T00:00"),
    # rule-v2: bare years where they cannot be numbers, and bare month names
    ("AgentDiet (2025) cuts cost.", "time:2025", "2025-01-01T00:00", "2026-01-01T00:00"),
    ("Cuconasu et al. (SIGIR 2024) found it.", "time:2024", "2024-01-01T00:00", "2025-01-01T00:00"),
    ("Gained 26.7pp on AIME 2024 overall.", "time:2024", "2024-01-01T00:00", "2025-01-01T00:00"),
    ("Embeddings spanning 2015-2021 monthly.", "time:2015/2021", "2015-01-01T00:00",
     "2022-01-01T00:00"),
    ("The June quality gaps are small.", "time:2026-06", "2026-06-01T00:00", "2026-07-01T00:00"),
])
def test_time_shapes(text, label, start, end):
    assert _interval(text) == (label, start, end)


def test_a_month_day_takes_the_year_nearest_the_anchor_preferring_the_past():
    january = datetime(2027, 1, 5, tzinfo=timezone.utc)
    assert values("Reviewed Dec 30 with the team.", january, "time") == ["time:2026-12-30"]
    assert values("Due Jan 12 at noon.", january, "time") == ["time:2027-01-12"]


def test_without_an_anchor_only_self_contained_expressions_resolve():
    assert values("Shipped 2026-10-03, broke yesterday, fixed Oct 5.", None, "time") == [
        "time:2026-10-03"]


@pytest.mark.parametrize("text", [
    "The job may 3 times retry.",            # lowercase "may" is a verb
    "Out of 2000 iterations, 12 failed.",   # a count, not a year
    "After 2048 nodes the fold slowed.",
    "Invalid date 2026-13-45 in the log.",
    "The march toward release.",
    "Ran 2048 tokens through it.",          # a count after a capitalized word
    "Cap (2048) per batch.",                # outside the plausible years
    "May we retry?",                        # "May" is never read alone
])
def test_near_misses_are_not_times(text):
    assert values(text, phrase_type="time") == []


NEW_YORK = ZoneInfo("America/New_York")


def _zoned(text, anchor, tz):
    (p,) = [p for p in annotate_rule(text, anchor, tz) if p.type == "time"]
    return (p.value_norm, p.t_from.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
            p.t_to.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"))


@pytest.mark.parametrize("text, expected", [
    # A calendar day is the zone's day: New York's October 13 starts at 04:00Z (EDT).
    ("What was done on October 13?", ("time:2026-10-13", "2026-10-13T04:00Z", "2026-10-14T04:00Z")),
    ("What was done on 2026-10-13?", ("time:2026-10-13", "2026-10-13T04:00Z", "2026-10-14T04:00Z")),
    # DST ends on 2026-11-01 in New York, so that day is 25 hours long.
    ("What happened on 2026-11-01?", ("time:2026-11-01", "2026-11-01T04:00Z", "2026-11-02T05:00Z")),
    ("Anything last week?", ("time:2026-W41", "2026-10-05T04:00Z", "2026-10-12T04:00Z")),
    ("What did we ship in September?", ("time:2026-09", "2026-09-01T04:00Z", "2026-10-01T04:00Z")),
    # An instant is the same instant in any zone; a clock time without an offset is the zone's.
    ("Logged at 2026-10-03T14:03Z.", ("time:2026-10-03T14:03Z", "2026-10-03T14:03Z",
                                      "2026-10-03T14:04Z")),
    ("What ran at 2026-10-13 21:00?", ("time:2026-10-14T01:00Z", "2026-10-14T01:00Z",
                                       "2026-10-14T01:01Z")),
])
def test_a_zone_puts_the_calendar_in_the_askers_day(text, expected):
    asked = datetime(2026, 10, 14, 1, 30, tzinfo=timezone.utc)   # Oct 13, 21:30 in New York
    assert _zoned(text, asked, NEW_YORK) == expected


def test_today_and_yesterday_are_the_askers_dates_not_utcs():
    asked = datetime(2026, 10, 14, 1, 30, tzinfo=timezone.utc)   # Oct 13, 21:30 in New York
    assert _zoned("what happened yesterday?", asked, NEW_YORK) == (
        "time:2026-10-12", "2026-10-12T04:00Z", "2026-10-13T04:00Z")
    assert _zoned("what happened today?", asked, NEW_YORK)[0] == "time:2026-10-13"
    assert _zoned("what happened today?", asked, None)[0] == "time:2026-10-14"


def test_without_a_zone_the_calendar_is_utc_exactly_as_before():
    for text, *_rest in [("Measured on 2026-10-03 in dev.",), ("It broke yesterday.",),
                         ("Released Oct 3 to everyone.",), ("Nothing landed since 2026-09-28.",)]:
        utc = [(p.value_norm, p.t_from, p.t_to) for p in annotate_rule(text, ANCHOR)]
        explicit = [(p.value_norm, p.t_from, p.t_to)
                    for p in annotate_rule(text, ANCHOR, timezone.utc)]
        assert utc == explicit
        assert all(p.t_from.tzinfo is timezone.utc for p in annotate_rule(text, ANCHOR)
                   if p.type == "time")


def test_durations_are_quantities_not_times():
    assert values("Took 15 minutes.", phrase_type="time") == []
    assert values("Took 15 minutes.", phrase_type="quantity") == ["qty:duration"]
