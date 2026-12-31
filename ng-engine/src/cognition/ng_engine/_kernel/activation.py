"""ISO-8601 timestamp parsing for the NG kernel.

`parse_timestamp` normalizes the upstream timestamp formats (a trailing ``Z``, naive
strings) into aware UTC ``datetime`` objects. It is the only helper the rest of the
kernel imports from here (see ``contract.py``).

Contract
--------
Input : `parse_timestamp(ts)` — an ISO-8601 string (trailing `Z` and naive strings ok).
Output: an aware UTC `datetime`.
Pure  : no clock is read; deterministic given `ts`.
"""

from __future__ import annotations

from datetime import datetime, timezone


def parse_timestamp(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp to an aware UTC datetime.

    Upstream ISO-8601 stamps look like ``2026-06-13T15:30:48.746000Z``. Python 3.9's
    ``fromisoformat`` rejects the trailing ``Z`` and naive strings, so we normalize
    ``Z`` to ``+00:00`` and assume UTC when no offset is present.
    """
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
