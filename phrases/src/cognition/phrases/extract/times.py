"""Time expressions resolved to UTC intervals ``[t_from, t_to)``.

THE ANCHOR is the claim's own capture time (the node's ``timestamp``), not the time of annotation:
"yesterday" in a claim captured on 2026-10-03 means 2026-10-02 whenever it is read. Without an
anchor, only expressions that carry their own year resolve. Claim text is told to avoid relative
words (``ng_wpc_p/prompts.py``), so absolute forms dominate; the relative ones are here for the
documents and the minority of claims that keep them.

A month-day without a year takes the year that puts it nearest the anchor, preferring the past: a
claim mentions what happened far more often than what is planned. ``since X`` runs from X to the
end of the anchor's day. ``X to Y`` (also ``through``, ``until``, ``and``, dashes) becomes one
range, and its label spells both inclusive endpoints.

A bare year counts only where it cannot be a number: after a preposition, in parentheses, after a
capitalized name ("AIME 2024") or as a year range ("2015-2021"), and only between 1990 and the
year after the anchor.

THE ZONE (``tz``, UTC when omitted) says whose calendar a day, week, month, quarter or year is
in. Claims are written without one, so the write side keeps UTC calendar days exactly. A recall
question passes the asker's zone: "October 13" asked from New York is New York's
October 13, ``[04:00Z, 04:00Z next day)``, and "today" is the asker's date rather than UTC's. An
expression that names an instant (``2026-10-03T14:03Z``, "3 hours ago") is the same instant in
any zone; a clock time without an offset is read in the zone. The interval is still returned as
UTC-comparable instants, so a reader compares it with a stored instant directly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import List, Optional, Union

from .. import normalize
from ..types import Phrase

_MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8,
           "sep": 9, "oct": 10, "nov": 11, "dec": 12}
#: Capitalized only: lowercase "may" and "march" are verbs far more often than months.
_MONTH = (r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
          r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")
_ORD = r"(?:st|nd|rd|th)?"

_ISO_DATETIME = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::\d{2}(?:\.\d+)?)?"
                           r"\s*(Z|UTC|[+-]\d{2}:?\d{2})?(?![\w:])")
_ISO_DATE = re.compile(r"(?<![\w.-])(\d{4})-(\d{2})-(\d{2})(?![\w-])")
_MONTH_DAY_RANGE = re.compile(rf"\b{_MONTH}\s+(\d{{1,2}}){_ORD}\s*[-–]\s*(\d{{1,2}}){_ORD}"
                              rf"(?:,?\s+(\d{{4}}))?\b")
_MONTH_DAY = re.compile(rf"\b{_MONTH}\s+(\d{{1,2}}){_ORD}(?:,?\s+(\d{{4}}))?(?![\w:-])")
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}}){_ORD}\s+(?:of\s+)?{_MONTH}(?:,?\s+(\d{{4}}))?\b")
_MONTH_YEAR = re.compile(rf"\b{_MONTH}\s+(\d{{4}})\b")
_PREP_MONTH = re.compile(rf"\b(?:in|since|during|until|by|before|after|through|throughout|"
                         rf"from|early|late|mid-?)\s+{_MONTH}(?!\s+\d)\b")
_QUARTER = re.compile(r"\bQ([1-4])(?:\s*'(\d{2})|\s+(\d{4}))?\b|\b(\d{4})\s*-?Q([1-4])\b")
#: A following plural noun makes it a count ("after 2000 iterations"), not a year.
_PREP_YEAR = re.compile(r"\b(?:in|since|during|until|before|after|throughout)\s+"
                        r"((?:19|20)\d{2})(?![\w.,-]?\d)(?![\w.-])(?!\s+[A-Za-z]+s\b)")
_YEAR = r"(?:19|20)\d{2}"
#: "2015-2021", "2015–2021".
_YEAR_RANGE = re.compile(rf"(?<![\w.,-])({_YEAR})\s*[-–]\s*({_YEAR})(?![\w.,-]?\d)(?![\w-])")
#: A year in parentheses, alone or after a venue: "(2025)", "(SIGIR 2024)".
_PAREN_YEAR = re.compile(rf"\((?:[A-Za-z][\w&.-]*\s+){{0,3}}({_YEAR})\)")
#: A year right after a capitalized name: "AIME 2024", "AACL-IJCNLP 2026". A following plural
#: noun makes it a count ("Ran 2048 tokens").
_NAMED_YEAR = re.compile(rf"\b[A-Z][\w-]*[A-Za-z]\s({_YEAR})(?![\w.,-]?\d)(?![\w.-])"
                         r"(?!\s+[A-Za-z]+s\b)")
#: A full month name with no day after it ("the June quality gaps"); "May" is too often a verb.
_BARE_MONTH = re.compile(r"(?<![\w-])(January|February|March|April|June|July|August|September|"
                         r"October|November|December)(?!\s+\d)\b")
_SINCE = re.compile(r"\bsince\s+$", re.I)
_RANGE_JOIN = re.compile(r"^\s*(?:to|through|thru|until|till|and|-|–|—)\s*$", re.I)
_RANGE_LEAD = re.compile(r"\b(?:from|between)\s+$", re.I)

_NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                 "seven": 7, "eight": 8, "nine": 9, "ten": 10, "a couple of": 2}
_AGO = re.compile(r"\b(\d+|an?|one|two|three|four|five|six|seven|eight|nine|ten|a couple of)\s+"
                  r"(minute|hour|day|week|month|year)s?\s+ago\b", re.I)
_DAY_WORDS = re.compile(r"\b(earlier today|later today|today|this (?:morning|afternoon|evening)|"
                        r"tonight|yesterday|tomorrow)\b", re.I)
_PERIOD = re.compile(r"\b(last|previous|past|this|next)\s+(week|month|year|quarter)\b", re.I)
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_WEEKDAY = re.compile(r"\b(on|last|this past)\s+(Monday|Tuesday|Wednesday|Thursday|Friday|"
                      r"Saturday|Sunday)\b", re.I)

Anchor = Union[datetime, str, None]


def parse_anchor(value: Anchor) -> Optional[datetime]:
    """An aware UTC datetime from a datetime or an ISO-8601 string; ``None`` if unparseable."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


@dataclass
class _T:
    start: int
    end: int
    t_from: datetime
    t_to: datetime
    first: str               # label of the first endpoint
    last: str                # label of the last endpoint (== first for a single expression)
    confidence: float = 0.95
    #: Whether each endpoint is a calendar midnight (moved into the zone by `extract`) rather
    #: than an instant (kept as it is).
    cal_from: bool = True
    cal_to: bool = True


def _midnight(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)


def _day(d: date, start: int, end: int, confidence: float = 0.95) -> _T:
    label = normalize.day(d)
    return _T(start, end, _midnight(d), _midnight(d + timedelta(days=1)), label, label, confidence)


def _month_bounds(y: int, m: int):
    nxt = date(y + (m == 12), 1 if m == 12 else m + 1, 1)
    return _midnight(date(y, m, 1)), _midnight(nxt)


def _month(y: int, m: int, start: int, end: int, confidence: float = 0.95) -> _T:
    t_from, t_to = _month_bounds(y, m)
    label = normalize.month(y, m)
    return _T(start, end, t_from, t_to, label, label, confidence)


def _quarter(y: int, q: int, start: int, end: int, confidence: float = 0.95) -> _T:
    t_from, _ = _month_bounds(y, 3 * q - 2)
    _, t_to = _month_bounds(y, 3 * q)
    label = normalize.quarter(y, q)
    return _T(start, end, t_from, t_to, label, label, confidence)


def _year(y: int, start: int, end: int, confidence: float = 0.95) -> _T:
    label = normalize.year(y)
    return _T(start, end, _midnight(date(y, 1, 1)), _midnight(date(y + 1, 1, 1)), label, label,
              confidence)


def _safe_date(y: int, m: int, d: int) -> Optional[date]:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _nearest_year(m: int, d: int, anchor: datetime) -> Optional[date]:
    """The month-day nearest the anchor; a future date costs three times its distance."""
    best, best_cost = None, None
    for y in (anchor.year - 1, anchor.year, anchor.year + 1):
        cand = _safe_date(y, m, d)
        if cand is None:
            continue
        delta = (cand - anchor.date()).days
        cost = abs(delta) * (3 if delta > 7 else 1)
        if best_cost is None or cost < best_cost:
            best, best_cost = cand, cost
    return best


def _month_number(token: str) -> int:
    return _MONTHS[token[:3].lower()]


def _absolute(text: str, anchor: Optional[datetime], zone: Optional[tzinfo] = None) -> List[_T]:
    out: List[_T] = []
    for m in _ISO_DATETIME.finditer(text):
        y, mo, d, hh, mm, tz = m.groups()
        try:
            naive = datetime(int(y), int(mo), int(d), int(hh), int(mm))
        except ValueError:
            continue
        if not tz and zone is not None:
            # A clock time with no offset is the zone's.
            t = naive.replace(tzinfo=zone).astimezone(timezone.utc)
        else:
            offset = timedelta(0)
            if tz and tz not in ("Z", "UTC"):
                sign = 1 if tz[0] == "+" else -1
                digits = tz[1:].replace(":", "")
                offset = sign * timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
            t = (naive - offset).replace(tzinfo=timezone.utc)
        label = normalize.minute(t)
        out.append(_T(m.start(), m.end(), t, t + timedelta(minutes=1), label, label,
                      cal_from=False, cal_to=False))
    for m in _ISO_DATE.finditer(text):
        d = _safe_date(*(int(g) for g in m.groups()))
        if d:
            out.append(_day(d, m.start(), m.end()))
    for m in _MONTH_DAY_RANGE.finditer(text):
        mo, d1, d2, y = _month_number(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
        first = (_safe_date(int(y), mo, d1) if y else
                 (_nearest_year(mo, d1, anchor) if anchor else None))
        last = _safe_date(first.year, mo, d2) if first else None
        if first and last and first <= last:
            out.append(_T(m.start(), m.end(), _midnight(first), _midnight(last + timedelta(days=1)),
                          normalize.day(first), normalize.day(last), 0.95 if y else 0.85))
    for pattern, order in ((_MONTH_DAY, "md"), (_DAY_MONTH, "dm")):
        for m in pattern.finditer(text):
            if order == "md":
                mo, d, y = _month_number(m.group(1)), int(m.group(2)), m.group(3)
            else:
                d, mo, y = int(m.group(1)), _month_number(m.group(2)), m.group(3)
            if y:
                resolved, confidence = _safe_date(int(y), mo, d), 0.95
            elif anchor:
                resolved, confidence = _nearest_year(mo, d, anchor), 0.85
            else:
                continue
            if resolved:
                out.append(_day(resolved, m.start(), m.end(), confidence))
    for m in _MONTH_YEAR.finditer(text):
        out.append(_month(int(m.group(2)), _month_number(m.group(1)), m.start(), m.end()))
    if anchor:
        for m in _PREP_MONTH.finditer(text):
            mo = _month_number(m.group(1))
            first = _nearest_year(mo, 1, anchor)
            if first:
                out.append(_month(first.year, mo, m.start(1), m.end(), 0.85))
    for m in _QUARTER.finditer(text):
        if m.group(5):
            out.append(_quarter(int(m.group(4)), int(m.group(5)), m.start(), m.end()))
            continue
        q = int(m.group(1))
        if m.group(2):
            out.append(_quarter(2000 + int(m.group(2)), q, m.start(), m.end()))
        elif m.group(3):
            out.append(_quarter(int(m.group(3)), q, m.start(), m.end()))
        elif anchor:
            out.append(_quarter(anchor.year, q, m.start(), m.end(), 0.8))
    for m in _PREP_YEAR.finditer(text):
        out.append(_year(int(m.group(1)), m.start(1), m.end(1)))
    for m in _YEAR_RANGE.finditer(text):
        first, last = int(m.group(1)), int(m.group(2))
        if first < last and _plausible_year(first, anchor) and _plausible_year(last, anchor):
            out.append(_T(m.start(), m.end(), _midnight(date(first, 1, 1)),
                          _midnight(date(last + 1, 1, 1)), normalize.year(first),
                          normalize.year(last), 0.9))
    for pattern in (_PAREN_YEAR, _NAMED_YEAR):
        for m in pattern.finditer(text):
            y = int(m.group(1))
            if _plausible_year(y, anchor):
                out.append(_year(y, m.start(1), m.end(1), 0.85))
    if anchor:
        for m in _BARE_MONTH.finditer(text):
            mo = _month_number(m.group(1))
            first = _nearest_year(mo, 1, anchor)
            if first:
                out.append(_month(first.year, mo, m.start(), m.end(), 0.8))
    return out


def _plausible_year(y: int, anchor: Optional[datetime]) -> bool:
    """A bare four-digit number reads as a year only inside the span claims talk about."""
    return 1990 <= y <= (anchor.year + 1 if anchor else 2030)


def _monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _shift_months(d: date, months: int) -> date:
    total = d.year * 12 + (d.month - 1) + months
    y, m = divmod(total, 12)
    for day_number in (d.day, 30, 29, 28):
        shifted = _safe_date(y, m + 1, day_number)
        if shifted:
            return shifted
    raise AssertionError("unreachable")


def _relative(text: str, anchor: datetime) -> List[_T]:
    out: List[_T] = []
    today = anchor.date()
    for m in _DAY_WORDS.finditer(text):
        word = m.group(1).lower()
        offset = -1 if word == "yesterday" else 1 if word == "tomorrow" else 0
        out.append(_day(today + timedelta(days=offset), m.start(), m.end(), 0.85))
    for m in _PERIOD.finditer(text):
        which, unit = m.group(1).lower(), m.group(2).lower()
        step = {"last": -1, "previous": -1, "past": -1, "this": 0, "next": 1}[which]
        if unit == "week":
            start = _monday(today) + timedelta(weeks=step)
            label = normalize.iso_week(start)
            out.append(_T(m.start(), m.end(), _midnight(start), _midnight(start + timedelta(weeks=1)),
                          label, label, 0.85))
        elif unit == "month":
            first = _shift_months(today.replace(day=1), step)
            out.append(_month(first.year, first.month, m.start(), m.end(), 0.85))
        elif unit == "quarter":
            q = (today.month - 1) // 3 + step
            y = today.year + (q // 4)
            out.append(_quarter(y, q % 4 + 1, m.start(), m.end(), 0.85))
        else:
            out.append(_year(today.year + step, m.start(), m.end(), 0.85))
    for m in _AGO.finditer(text):
        raw = m.group(1).lower()
        n = int(raw) if raw.isdigit() else _NUMBER_WORDS.get(raw)
        unit = m.group(2).lower()
        if not n:
            continue
        if unit in ("minute", "hour"):
            instant = anchor - (timedelta(hours=n) if unit == "hour" else timedelta(minutes=n))
            floor = instant.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
            label = normalize.minute(floor)
            out.append(_T(m.start(), m.end(), floor, floor + timedelta(hours=1), label, label, 0.8,
                          cal_from=False, cal_to=False))
            continue
        if unit == "day":
            d = today - timedelta(days=n)
        elif unit == "week":
            d = today - timedelta(weeks=n)
        elif unit == "month":
            d = _shift_months(today, -n)
        else:
            d = _shift_months(today, -12 * n)
        out.append(_day(d, m.start(), m.end(), 0.8))
    for m in _WEEKDAY.finditer(text):
        target = _WEEKDAYS.index(m.group(2).lower())
        back = (today.weekday() - target) % 7
        if m.group(1).lower() != "on" and back == 0:
            back = 7
        out.append(_day(today - timedelta(days=back), m.start(), m.end(), 0.8))
    return out


def _longest_first(items: List[_T]) -> List[_T]:
    kept: List[_T] = []
    for item in sorted(items, key=lambda t: (-(t.end - t.start), t.start)):
        if all(item.end <= k.start or k.end <= item.start for k in kept):
            kept.append(item)
    return sorted(kept, key=lambda t: t.start)


def _merge_ranges(text: str, items: List[_T]) -> List[_T]:
    merged: List[_T] = []
    i = 0
    while i < len(items):
        cur = items[i]
        if i + 1 < len(items):
            nxt = items[i + 1]
            if _RANGE_JOIN.match(text[cur.end:nxt.start]) and cur.t_from < nxt.t_to:
                lead = _RANGE_LEAD.search(text[:cur.start])
                start = lead.start() if lead else cur.start
                merged.append(_T(start, nxt.end, cur.t_from, nxt.t_to, cur.first, nxt.last,
                                 min(cur.confidence, nxt.confidence), cur.cal_from, nxt.cal_to))
                i += 2
                continue
        merged.append(cur)
        i += 1
    return merged


def _since(text: str, items: List[_T], anchor: Optional[datetime]) -> List[_T]:
    if anchor is None:
        return items
    end = _midnight(anchor.date() + timedelta(days=1))
    out = []
    for item in items:
        lead = _SINCE.search(text[:item.start])
        if lead and item.t_from < end and item.first == item.last:
            out.append(_T(lead.start(), item.end, item.t_from, end, item.first,
                          normalize.day(anchor.date()), item.confidence, item.cal_from, True))
        else:
            out.append(item)
    return out


def _in_zone(midnight: datetime, zone: tzinfo) -> datetime:
    """The zone's midnight on the calendar date a UTC midnight names."""
    return datetime(midnight.year, midnight.month, midnight.day, tzinfo=zone)


def extract(text: str, anchor: Anchor = None, tz: Optional[tzinfo] = None) -> List[Phrase]:
    """Time phrases in ``text``; ``tz`` is the calendar's zone, UTC when ``None`` (module
    docstring, THE ZONE)."""
    zone = None if tz is None or tz is timezone.utc else tz
    at = parse_anchor(anchor)
    local = at.astimezone(zone) if at is not None and zone is not None else at
    atoms = _absolute(text, local, zone) + (_relative(text, local) if local else [])
    resolved = _since(text, _merge_ranges(text, _longest_first(atoms)), local)
    out = []
    for t in resolved:
        t_from, t_to = t.t_from, t.t_to
        if zone is not None:
            t_from = _in_zone(t_from, zone) if t.cal_from else t_from
            t_to = _in_zone(t_to, zone) if t.cal_to else t_to
        out.append(Phrase(type="time", value_norm=normalize.time_value(t.first, t.last),
                          source="rule", confidence=t.confidence, start=t.start, end=t.end,
                          value_raw=text[t.start:t.end], t_from=t_from, t_to=t_to, priority=2))
    return out
