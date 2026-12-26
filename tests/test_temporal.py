from tear.temporal import (date_to_days, days_to_date, extract_from_to_dates, extract_target_dates,
                           extract_target_dates_extended, extract_temporal_cue, target_days)


def test_cues_are_substrings():
    assert extract_temporal_cue("After 2006-01-05, who was the first to visit Iraq?") == ["first", "after"]
    assert extract_temporal_cue("Who visited Iraq?") == []


def test_original_regex_only_iso_dates():
    assert extract_target_dates("before 2014-10-21, who ...") == [{"type": "before", "date": "2014-10-21"}]
    assert extract_target_dates("after 12 May 2011, which country ...") == []


def _dates(q):
    return [(x["type"], x["date"]) for x in extract_target_dates_extended(q)]


def test_extended_parser_forms():
    assert _dates("After 12 May 2011, which country did Cambodia denounce?") == [("after", "2011-05-12")]
    assert _dates("before May 2011") == [("before", "2011-05-01")]
    assert _dates("after May 2011") == [("after", "2011-05-31")]
    assert _dates("after 2011-05 who") == [("after", "2011-05-31")]
    assert _dates("before 2011 who") == [("before", "2011-01-01")]
    assert _dates("after the year 2011") == [("after", "2011-12-31")]
    assert _dates("before China, who") == []


def test_target_days_and_round_trip():
    td = target_days("Before 2007-10-31, which country did China threaten last?", "full")
    assert td == [("before", date_to_days("2007-10-31"))]
    assert days_to_date(date_to_days("2007-10-31")) == "2007-10-31"


def test_from_to():
    assert extract_from_to_dates("Who was affiliated to X from 2005-01-01 to end of time?") == ("2005-01-01", "end of time")
    assert extract_from_to_dates("Who visited Iraq?") is None


# --------------------------------------------------------------------------- date parser v2
import pytest  # noqa: E402

from tear.temporal import extract_target_dates_v2  # noqa: E402

V2_FORMS = [
    ("After Sep, 2011, which country did Thailand negotiate with?", [("after", "2011-09-30")]),
    ("Who wanted to cooperate with Ethiopia before Sep 2011?", [("before", "2011-09-01")]),
    ("after Sep. 2011 who", [("after", "2011-09-30")]),
    ("after Sept 2011 who", [("after", "2011-09-30")]),
    ("Before Aug, 2006, who wanted to cooperate with Ethiopia?", [("before", "2006-08-01")]),
    ("Which country did Cambodia request for after Jun 2, 2014?", [("after", "2014-06-02")]),
    ("before 5 Sep 2011 who", [("before", "2011-09-05")]),
    ("Who requested for China after December 1st, 2015?", [("after", "2015-12-01")]),
    ("After November, 2006, who received Comoros's visit?", [("after", "2006-11-30")]),
    ("after Dec, 2012 who", [("after", "2012-12-31")]),
    # forms the v1 extended parser already read are unchanged
    ("After 12 May 2011, which country did Cambodia denounce?", [("after", "2011-05-12")]),
    ("before May 2011", [("before", "2011-05-01")]),
    ("after 2011-05 who", [("after", "2011-05-31")]),
    ("before the year 2011", [("before", "2011-01-01")]),
    ("Before 2007-10-31, which country did China threaten last?", [("before", "2007-10-31")]),
    ("before China, who", []),
    ("before Feb 30, 2011", []),                    # invalid day: no date rather than a guess
]


@pytest.mark.parametrize("question,expected", V2_FORMS)
def test_parser_v2_forms(question, expected):
    assert [(x["type"], x["date"]) for x in extract_target_dates_v2(question)] == expected


def test_parser_v1_and_full_mode_unchanged():
    q = "After Sep, 2011, which country did Thailand negotiate with?"
    assert extract_target_dates_extended(q) == []                     # v1: not read (kept for reproduction)
    assert target_days(q, "any") == [] and target_days(q, "any", "v1") == []
    assert target_days(q, "any", "v2") == [("after", date_to_days("2011-09-30"))]
    assert target_days("before Sep 2011", "full", "v2") == []          # original TEAR regex mode ignores the parser


# --------------------------------------------------------------------------- stated period ('in 2014', 'on 22 February 2010')
from tear.temporal import explicit_period, period_bounds  # noqa: E402

PERIOD_FORMS = [
    # day
    ("Who visited China on 22 February 2010?", ("day", "2010-02-22")),
    ("On the 21st of November 2015, who condemned France?", ("day", "2015-11-21")),
    ("In Jun 4th, 2008, who would wish to visit France?", ("day", "2008-06-04")),
    ("On Feb 9, 2006, which country wanted to cooperate with Japan?", ("day", "2006-02-09")),
    ("Who denounced Iran on 30.11.2011?", ("day", "2011-11-30")),               # dotted: day first
    ("On 2010-04-9, which country praised Iran?", ("day", "2010-04-09")),       # one-digit day
    ("Who praised Iran on 2008-01-07?", ("day", "2008-01-07")),
    # month
    ("In Sep, 2013, who asked for Japan?", ("month", "2013-09-01")),
    ("In February 2007, who made an appeal to Mauritania?", ("month", "2007-02-01")),
    ("Who accused Iran in December of 2006?", ("month", "2006-12-01")),
    ("Who would wish to visit Ireland in July, the year of 2007?", ("month", "2007-07-01")),
    ("Who visited Colombia in November, year 2008?", ("month", "2008-11-01")),
    ("Who praised Japan in 2005-10?", ("month", "2005-10-01")),
    ("In the year 2015-10, which country would like to cooperate with Japan?", ("month", "2015-10-01")),
    # year
    ("Who was the first to visit Kuwait in 2012?", ("year", "2012-01-01")),
    ("Who would want to cooperate with Guatemala in the year 2014?", ("year", "2014-01-01")),
    # not a stated period
    ("Before 22 February 2010, who visited China?", None),
    ("Who visited China after 2012?", None),
    ("Who visited France in the same month as Iran?", None),
    ("In which year did Tzipi Livni make optimistic remarks about France?", None),
    ("Who visited China on 31 June 2010?", None),                                # invalid day: no period, no guess
    ("Who visited Japan after Iran on 9 April 2005?", None),                     # before/after guard: the date dates Iran
    ("After Iran, who made an appeal in August 2015?", None),
    ("Who investigated France before April in 2006?", None),
]


@pytest.mark.parametrize("question,expected", PERIOD_FORMS)
def test_explicit_period_forms(question, expected):
    got = explicit_period(question)
    assert (got if got is None else (got[0], days_to_date(got[1]))) == expected


def test_explicit_period_bounds_and_design_switches():
    gran, days = explicit_period("Who praised Japan in February 2008?")
    assert [days_to_date(x) for x in period_bounds(days, gran)] == ["2008-02-01", "2008-02-29"]
    gran, days = explicit_period("Who visited Iran in 2013?")
    assert [days_to_date(x) for x in period_bounds(days, gran)] == ["2013-01-01", "2013-12-31"]
    from tear.temporal import _explicit_period
    q = "Who denounced Iran on 03.11.2011?"
    assert days_to_date(_explicit_period(q)[1]) == "2011-11-03"                  # day first
    assert days_to_date(_explicit_period(q, dotted="mdy")[1]) == "2011-03-11"    # the dev-design alternative
    assert _explicit_period("Who visited Iran in July, the year of 2007?", year_phrase=False) is None
    assert _explicit_period("After Iran, who made an appeal in August 2015?", guard=False) is not None
    assert _explicit_period("Before 2013, who visited Iran?", anywhere=True, guard=False) is not None
