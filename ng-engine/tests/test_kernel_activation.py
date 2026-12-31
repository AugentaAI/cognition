"""Tests for the kernel's ISO-8601 timestamp parser."""
from __future__ import annotations

from cognition.ng_engine._kernel.activation import parse_timestamp


def test_parse_timestamp_handles_z_and_offset_and_naive():
    z = parse_timestamp("2026-06-13T15:30:48.746000Z")
    off = parse_timestamp("2026-06-13T15:30:48.746000+00:00")
    assert z == off
    assert z.tzinfo is not None                          # always aware UTC
    naive = parse_timestamp("2026-06-13T15:30:48")
    assert naive.tzinfo is not None                      # assumed UTC
