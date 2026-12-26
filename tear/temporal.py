"""Dates, temporal cue words and before/after target dates.

`extract_temporal_cue` and `extract_target_dates` are verbatim ports of the original TEAR code
(retrieval_temporal.Retrieval.extract_temporal_cue / extract_target_date). `extract_target_dates_extended` is an
extension (not in the original code) for the date forms that the TimeR4 rewritten questions actually use; parser v2
(`version="v2"`) also reads month abbreviations and punctuation ('Sep, 2011', 'Sept. 2011', 'Sep 5, 2011', '5 Sep 2011').
"""
from __future__ import annotations

import calendar
import re
from datetime import date

# Sentinel day numbers for TimelineKGQA open intervals ('beginning of time' / 'end of time').
NEG_INF_DAYS = -10**8
POS_INF_DAYS = 10**8
_EPOCH = date(1970, 1, 1)


def date_to_days(s: str) -> int | None:
    """'YYYY-MM-DD' -> days since 1970-01-01; None if not parseable."""
    try:
        y, m, d = s.split("-")
        return (date(int(y), int(m), int(d)) - _EPOCH).days
    except Exception:
        return None


def days_to_date(n: int) -> str:
    if n <= NEG_INF_DAYS:
        return "beginning of time"
    if n >= POS_INF_DAYS:
        return "end of time"
    return (date.fromordinal(_EPOCH.toordinal() + int(n))).isoformat()


# --------------------------------------------------------------------------- cue words (ported)
CUES = ["first", "last", "before", "after"]


def extract_temporal_cue(question: str) -> list[str]:
    """Substring test of each cue on the lower-cased question (original TEAR rule)."""
    q = question.lower()
    return [c for c in CUES if c in q]


# --------------------------------------------------------------------------- target dates
def extract_target_dates(question: str) -> list[dict]:
    """Original TEAR rule: 'before|after YYYY-MM-DD' pairs, before-matches first."""
    q = question.lower()
    out = []
    for prefix in ("before", "after"):
        for m in re.finditer(prefix + r"\s+(\d{4}-\d{2}-\d{2})", q):
            out.append({"type": prefix, "date": m.group(1)})
    return out


_MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                               "september", "october", "november", "december"])}


def _month_bounds(y: int, m: int, prefix: str) -> str:
    """'before <month>' -> first day of that month; 'after <month>' -> first day of the next month."""
    if prefix == "before":
        return f"{y:04d}-{m:02d}-01"
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{ny:04d}-{nm:02d}-01"


def _last_day(y: int, m: int) -> str:
    return f"{y:04d}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"


def extract_target_dates_extended(question: str) -> list[dict]:
    """Also parses 'before|after 12 May 2011', 'May 12, 2011', 'May 2011', '2011-05', '2011' / 'the year 2011'.

    A partial date becomes the boundary day so that the strict comparison still holds
    (before May 2011 -> t < 2011-05-01; after May 2011 -> t > 2011-05-31).
    """
    q = question.lower()
    out = []
    seen = set()
    mon = "|".join(_MONTHS)
    pats = [
        (r"(before|after)\s+(\d{4}-\d{2}-\d{2})", "iso"),
        (r"(before|after)\s+(\d{1,2})\s+(" + mon + r")\s+(\d{4})", "dmy"),
        (r"(before|after)\s+(" + mon + r")\s+(\d{1,2}),?\s+(\d{4})", "mdy"),
        (r"(before|after)\s+(" + mon + r")\s+(\d{4})", "my"),
        (r"(before|after)\s+(\d{4})-(\d{2})(?!-)", "ym"),
        (r"(before|after)\s+(?:the\s+year\s+)?(\d{4})(?![-\d])", "y"),
    ]
    for pat, kind in pats:
        for m in re.finditer(pat, q):
            if m.start() in seen:
                continue
            prefix = m.group(1)
            try:
                if kind == "iso":
                    d = m.group(2)
                elif kind == "dmy":
                    d = f"{int(m.group(4)):04d}-{_MONTHS[m.group(3)]:02d}-{int(m.group(2)):02d}"
                elif kind == "mdy":
                    d = f"{int(m.group(4)):04d}-{_MONTHS[m.group(2)]:02d}-{int(m.group(3)):02d}"
                elif kind == "my":
                    y, mo = int(m.group(3)), _MONTHS[m.group(2)]
                    d = _month_bounds(y, mo, prefix) if prefix == "before" else _last_day(y, mo)
                elif kind == "ym":
                    y, mo = int(m.group(2)), int(m.group(3))
                    d = _month_bounds(y, mo, prefix) if prefix == "before" else _last_day(y, mo)
                else:
                    y = int(m.group(2))
                    d = f"{y:04d}-01-01" if prefix == "before" else f"{y:04d}-12-31"
                if date_to_days(d) is None:
                    continue
            except (KeyError, ValueError):
                continue
            seen.add(m.start())
            out.append({"type": prefix, "date": d, "form": kind})
    return out


# --------------------------------------------------------------------------- parser v2: abbreviations and punctuation
_MONTHS_V2 = dict(_MONTHS)
_MONTHS_V2.update({m[:3]: i for m, i in _MONTHS.items()})
_MONTHS_V2["sept"] = 9
_MON_V2 = "|".join(sorted(_MONTHS_V2, key=len, reverse=True))     # longest first: 'september' before 'sept' / 'sep'
_M = r"(" + _MON_V2 + r")\.?"                                        # month name or abbreviation, optional period


def extract_target_dates_v2(question: str) -> list[dict]:
    """Parser v2: everything extract_target_dates_extended reads, plus month abbreviations (3 letters, 'sept'), a period
    after the month and a comma between month and year:
      'before|after 2011-05-12' | '12 May 2011' / '5 Sep 2011' | 'May 12, 2011' / 'Sep 5, 2011' / 'Sep. 5th 2011'
      | 'May 2011' / 'Sep, 2011' / 'Sep. 2011' / 'Sept 2011' | '2011-05' | '2011' / 'the year 2011'.
    Boundaries as in the extended parser: before <month> -> the 1st of that month; after <month> -> its last day;
    a year alone -> January 1st / December 31st."""
    q = question.lower()
    out, seen = [], set()
    pats = [
        (r"(before|after)\s+(\d{4}-\d{2}-\d{2})", "iso"),
        (r"(before|after)\s+(\d{1,2})(?:st|nd|rd|th)?\s+" + _M + r",?\s+(\d{4})", "dmy"),
        (r"(before|after)\s+" + _M + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", "mdy"),
        (r"(before|after)\s+" + _M + r",?\s+(\d{4})", "my"),
        (r"(before|after)\s+(\d{4})-(\d{2})(?!-)", "ym"),
        (r"(before|after)\s+(?:the\s+year\s+)?(\d{4})(?![-\d])", "y"),
    ]
    for pat, kind in pats:
        for m in re.finditer(pat, q):
            if m.start() in seen:
                continue
            prefix = m.group(1)
            try:
                if kind == "iso":
                    d = m.group(2)
                elif kind == "dmy":
                    d = f"{int(m.group(4)):04d}-{_MONTHS_V2[m.group(3)]:02d}-{int(m.group(2)):02d}"
                elif kind == "mdy":
                    d = f"{int(m.group(4)):04d}-{_MONTHS_V2[m.group(2)]:02d}-{int(m.group(3)):02d}"
                elif kind == "my":
                    y, mo = int(m.group(3)), _MONTHS_V2[m.group(2)]
                    d = _month_bounds(y, mo, prefix) if prefix == "before" else _last_day(y, mo)
                elif kind == "ym":
                    y, mo = int(m.group(2)), int(m.group(3))
                    d = _month_bounds(y, mo, prefix) if prefix == "before" else _last_day(y, mo)
                else:
                    y = int(m.group(2))
                    d = f"{y:04d}-01-01" if prefix == "before" else f"{y:04d}-12-31"
                if date_to_days(d) is None:
                    continue
            except (KeyError, ValueError):
                continue
            seen.add(m.start())
            out.append({"type": prefix, "date": d, "form": kind})
    return out


DATE_PARSERS = ("v1", "v2")


def target_days(question: str, granularity: str = "full", parser: str = "v1") -> list[tuple[str, int]]:
    """[(before|after, day number)] from the question. granularity 'full' = original TEAR regex (parser ignored);
    'any' = extended parser, version v1 (first release) or v2 (abbreviations and punctuation)."""
    if granularity == "any":
        tds = extract_target_dates_v2(question) if parser == "v2" else extract_target_dates_extended(question)
    else:
        tds = extract_target_dates(question)
    out = [(x["type"], date_to_days(x["date"])) for x in tds]
    return [(a, b) for a, b in out if b is not None]


def extract_from_to_dates(question: str) -> tuple[str, str] | None:
    """TimelineKGQA simple questions: 'from X to Y' where X, Y are dates or open-interval words."""
    q = question.lower()
    tok = r"(\d{4}-\d{2}-\d{2}|beginning of time|end of time)"
    m = re.search(r"from\s+" + tok + r"\s+to\s+" + tok, q)
    if not m:
        return None
    return m.group(1), m.group(2)


# --------------------------------------------------------------------------- same-period constraints (equal window)
SAME_PERIOD = re.compile(r"\b(?:in|on|during|at)\s+the\s+same\s+(day|month|year)\s+(?:as|of|that)\s+", re.I)
_GRAN_ORDER = {"day": 0, "month": 1, "year": 2}


def same_period(question: str) -> tuple[str, str] | None:
    """'... in the same month as X ...' -> ('month', the text after 'as'/'of'); None without a same-period phrase."""
    m = SAME_PERIOD.search(question)
    return (m.group(1).lower(), question[m.end():]) if m else None


def explicit_same_period(question: str) -> tuple[str, int] | None:
    """A same-period constraint whose reference is written as a date, as in the TimeR4 rewrites ('in the same month of
    2015-09-03', 'on the same day as 2009-04-11', 'in the same month of 2011-11'): (granularity, day number). A
    reference coarser than the stated granularity widens the period ('same day of 2011-11' -> that month)."""
    sp = same_period(question)
    if not sp:
        return None
    m = re.match(r"\s*(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?(?![\d-])", sp[1])
    if not m:
        return None
    y, mo, d = m.group(1), m.group(2) or "01", m.group(3) or "01"
    precision = "day" if m.group(3) else "month" if m.group(2) else "year"
    days = date_to_days(f"{y}-{mo}-{d}")
    if days is None:
        return None
    gran = max(sp[0], precision, key=_GRAN_ORDER.get)
    return gran, days


def period_bounds(days: int, granularity: str) -> tuple[int, int]:
    """Inclusive [first, last] day numbers of the day / month / year that contains `days`."""
    dt = date.fromordinal(_EPOCH.toordinal() + int(days))
    if granularity == "day":
        lo = hi = dt
    elif granularity == "month":
        lo, hi = dt.replace(day=1), dt.replace(day=calendar.monthrange(dt.year, dt.month)[1])
    else:
        lo, hi = date(dt.year, 1, 1), date(dt.year, 12, 31)
    return (lo - _EPOCH).days, (hi - _EPOCH).days


# --------------------------------------------------------------------------- stated period: 'in 2014', 'on 22 February 2010'
# Added 2026-11-21 (results/prereg_date_window.md; forms and orders fixed on the MultiTQ dev split,
# scripts/31_date_window_dev_design.py -> results/date_window_dev_design.csv; the test split was not used for them).
# A date that follows 'in' or 'on' names the period the fact must lie in: a day, a month or a year. The window and TR's
# valid candidates use it exactly like a same-period anchor (features.py, date_window=True).
_MON_RX = r"(?:" + _MON_V2 + r")\b\.?"
_YEAR_WORDS = r"(?:(?:the\s+)?year\s+(?:of\s+)?)?"
_ORD = r"(?:st|nd|rd|th)?"


def _period_patterns(anywhere: bool, year_phrase: bool, dotted: str):
    lead = r"(?<![\w-])" if anywhere else r"(?<![\w-])(?:in|on)\s+"
    yw = _YEAR_WORDS if year_phrase else ""
    dd, mm = ("1", "2") if dotted == "dmy" else ("2", "1")
    # (regex, kind); the groups of each kind are read in explicit_period
    return [
        (lead + r"(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)", "iso"),
        (lead + r"(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d)", "dotted"),
        (lead + r"(?:the\s+)?(\d{1,2})" + _ORD + r"\s+(?:of\s+)?" + _M + r",?\s+" + yw + r"(\d{4})(?!\d)", "dmy"),
        (lead + _M + r"\s+(\d{1,2})" + _ORD + r",?\s+" + yw + r"(\d{4})(?!\d)", "mdy"),
        (lead + _M + r",?\s+(?:of\s+)?" + yw + r"(\d{4})(?![\d-])", "my"),
        (lead + yw + r"(\d{4})-(\d{1,2})(?![\d-])", "ym"),
        (lead + yw + r"(\d{4})(?![\d-])", "y"),
    ], dotted


_BEFORE_AFTER = re.compile(r"\b(?:before|after)\b")


def _explicit_period(question: str, anywhere: bool = False, year_phrase: bool = True, dotted: str = "dmy",
                     guard: bool = True):
    q = question.lower()
    if guard and _BEFORE_AFTER.search(q):
        return None
    pats, dotted = _period_patterns(anywhere, year_phrase, dotted)
    best = None
    for rx, kind in pats:
        for m in re.finditer(rx, q):
            if best is None or (m.start(), -(m.end() - m.start())) < (best[0].start(), -(best[0].end() - best[0].start())):
                best = (m, kind)
            break                                   # first match of this form only; the earliest form overall wins
    if best is None:
        return None
    m, kind = best
    g = m.groups()
    try:
        if kind == "iso":
            gran, d = "day", f"{int(g[0]):04d}-{int(g[1]):02d}-{int(g[2]):02d}"
        elif kind == "dotted":
            day, mon = (g[0], g[1]) if dotted == "dmy" else (g[1], g[0])
            gran, d = "day", f"{int(g[2]):04d}-{int(mon):02d}-{int(day):02d}"
        elif kind == "dmy":
            gran, d = "day", f"{int(g[2]):04d}-{_MONTHS_V2[g[1]]:02d}-{int(g[0]):02d}"
        elif kind == "mdy":
            gran, d = "day", f"{int(g[2]):04d}-{_MONTHS_V2[g[0]]:02d}-{int(g[1]):02d}"
        elif kind == "my":
            gran, d = "month", f"{int(g[1]):04d}-{_MONTHS_V2[g[0]]:02d}-01"
        elif kind == "ym":
            gran, d = "month", f"{int(g[0]):04d}-{int(g[1]):02d}-01"
        else:
            gran, d = "year", f"{int(g[0]):04d}-01-01"
    except (KeyError, ValueError):
        return None
    days = date_to_days(d)
    return None if days is None else (gran, days)


def explicit_period(question: str) -> tuple[str, int] | None:
    """The period a question states with 'in' or 'on' followed by a date: (granularity, day number of its first day),
    or None. Forms (after 'in'/'on'; month names may be abbreviated, 'Sep,' / 'Sep.' / 'Sept'; 'the year (of)' may
    precede the year):
      day    '2010-02-22' | '22.02.2010' (day first) | '22 February 2010' / 'the 21st of November 2015' |
             'Feb 22, 2010' / 'Jun 4th, 2008'
      month  'February 2010' / 'Feb, 2010' / 'February of 2010' / 'July, the year of 2007' | '2010-02'
      year   '2010' / 'the year 2010'
    A date after 'before' / 'after' is not a period (see extract_target_dates_v2), nor is 'in the same month as ...'
    (same_period). A question with a before / after constraint states no period at all: its dates bound the constraint
    or date the reference event ('Who visited Japan after Iran on 9 April 2005?'). Pair it with
    period_bounds(days, granularity)."""
    return _explicit_period(question)
