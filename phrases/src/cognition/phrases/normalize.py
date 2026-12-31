"""The one normalized spelling of every phrase value.

Extractors use these functions for both documents and queries.

Conventions:
- a lowercase prefix naming the kind of value, then ``:``;
- identifiers and hosts are lowercased; paths and branches keep their case (file systems and git
  are case-sensitive), and a case-insensitive basename alias (``file:``) rides beside each file;
- GitHub issues and pull requests share one number space per repository, so both are ``gh:<n>``.
"""
from __future__ import annotations

from datetime import date, datetime, timezone

# ------------------------------------------------------------------ identifiers


def ticket(key: str, number: str | int) -> str:
    """A tracker key such as ``DEMO-12`` -> ``ticket:demo-12``. ``GH-42`` is GitHub's own."""
    if key.upper() == "GH":
        return github(number)
    return f"ticket:{key.lower()}-{int(number)}"


def github(number: str | int) -> str:
    return f"gh:{int(number)}"


def sha(value: str) -> str:
    return f"sha:{value.lower()}"


def uuid(value: str) -> str:
    return f"uuid:{value.lower()}"


def arxiv(value: str) -> str:
    return f"arxiv:{value.lower()}"


def version(value: str) -> str:
    return f"ver:{value.lstrip('vV')}"


def symbol(value: str) -> str:
    """A code symbol, case-folded: queries rarely reproduce an identifier's exact casing."""
    return f"sym:{value.rstrip('()').lower()}"


def branch(value: str) -> str:
    return f"branch:{value}"


def name(value: str) -> str:
    """A product, project or benchmark name written like a type (``DemoBook``, ``TeaShop``): not a
    code symbol, but still a key a question names exactly, so it is kept under its own prefix."""
    return f"name:{value.lower()}"


def workspace(value: str) -> str:
    """A workspace by its slug or id (``example-team``, ``ws-abcdef123456``)."""
    return f"workspace:{value.lower()}"


# ------------------------------------------------------------------ locations


def path(value: str) -> str:
    value = value[2:] if value.startswith("./") else value
    return f"path:{value.rstrip('/')}"


def file(basename: str) -> str:
    return f"file:{basename.lower()}"


def url(host: str, path_part: str = "") -> str:
    return f"url:{host.lower()}{path_part.rstrip('/')}"


def host(value: str) -> str:
    return f"host:{value.lower()}"


_ENVIRONMENTS = {"prod": "prod", "production": "prod", "staging": "staging", "stage": "staging",
                 "dev": "dev", "development": "dev"}


def environment(word: str) -> str:
    return f"env:{_ENVIRONMENTS[word.lower()]}"


def namespace(value: str) -> str:
    return f"ns:{value.lower()}"


def service(value: str) -> str:
    return f"service:{value.lower()}"


# ------------------------------------------------------------------ time
# Endpoints are spelled at their own granularity; a range is ``<start>/<end>`` with BOTH ends
# inclusive in the label (the stored ``t_to`` is exclusive).


def day(d: date) -> str:
    return d.isoformat()


def minute(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def month(year: int, month_number: int) -> str:
    return f"{year:04d}-{month_number:02d}"


def quarter(year: int, q: int) -> str:
    return f"{year:04d}-Q{q}"


def iso_week(d: date) -> str:
    year, week, _ = d.isocalendar()
    return f"{year:04d}-W{week:02d}"


def year(y: int) -> str:
    return f"{y:04d}"


def time_value(start_label: str, end_label: str | None = None) -> str:
    if end_label is None or end_label == start_label:
        return f"time:{start_label}"
    return f"time:{start_label}/{end_label}"


# ------------------------------------------------------------------ quantities

DIMENSIONS = ("duration", "bytes", "tokens", "percent", "pp", "usd", "eur", "ratio", "count")


def quantity(dimension: str, noun: str | None = None) -> str:
    if dimension not in DIMENSIONS:
        raise ValueError(f"unknown quantity dimension {dimension!r}")
    if dimension == "count":
        return f"qty:count:{(noun or 'item').lower()}"
    return f"qty:{dimension}"


# ------------------------------------------------------------------ model labels


def label(phrase_type: str, sublabel: str) -> str:
    return f"{phrase_type}:{sublabel}"
