from __future__ import annotations

from datetime import date

import pytest

from bharat_law.query.dates import read_dates

TODAY = date(2026, 12, 22)


@pytest.mark.parametrize(("text", "as_of"), [
    ("was IPC 302 in force on 1 July 2024?", date(2024, 7, 1)),
    ("on 1st July, 2024", date(2024, 7, 1)),
    ("on the 30th of June 2024", date(2024, 6, 30)),
    ("July 1, 2024", date(2024, 7, 1)),
    ("dated 05/06/2024", date(2024, 6, 5)),  # day first, as in India
    ("on 5.6.2024", date(2024, 6, 5)),
    ("as of 2024-06-05", date(2024, 6, 5)),
    ("in June 2024", date(2024, 6, 30)),  # the law did not change within the month
    ("in 2020", date(2020, 12, 31)),
    ("in December 2026", TODAY),  # not later than today
    ("before 1 July 2024", date(2024, 6, 30)),
    ("before the BNS", date(2024, 6, 30)),
    ("before the new criminal laws came", date(2024, 6, 30)),
    ("prior to the Bharatiya Nyaya Sanhita", date(2024, 6, 30)),
    ("until 2019", date(2019, 12, 31)),
    # no single day meant
    ("after 1 July 2024", None),
    ("since 2018", None),
    ("punishment for murder", None),
    ("before BNS 103", None),
    ("Indian Penal Code, 1860", None),
    ("a fine of 2000 rupees", None),
    ("section 2020", None),
])
def test_the_day_a_question_is_about(text, as_of):
    dates = read_dates(text, TODAY)
    assert dates.problem is None
    assert dates.as_of(TODAY) == (as_of, None)


@pytest.mark.parametrize(("text", "why"), [
    ("in 2024", "changed on 1 July 2024"),
    ("in July 2024", None),  # changed on its first day: the whole month has the new law
    ("on 31 June 2024", "31 June 2024"),
    ("on 45/13/2024", "45/13/2024"),
    ("on 1 July 2030", "future"),
    ("offence on 1 May 2024 and FIR on 5 July 2024", "several dates"),
])
def test_unclear_dates_are_reported_not_guessed(text, why):
    dates = read_dates(text, TODAY)
    as_of, problem = dates.as_of(TODAY)
    if why is None:
        assert (as_of, problem) == (date(2024, 7, 31), None)
    else:
        assert as_of is None and why in problem


def test_the_same_day_twice_is_one_date():
    assert read_dates("on 1 May 2024 (01.05.2024)", TODAY).as_of(TODAY) == (date(2024, 5, 1), None)


@pytest.mark.parametrize(("text", "years"), [
    ("Supreme Court in 2019 on bail", (2019, 2019)),
    ("judgments since 2018", (2018, None)),
    ("judgments after 2018", (2019, None)),
    ("judgments before 2000", (None, 1999)),
    ("rulings between 2010 and 2015", (2010, 2015)),
    ("rulings from 2010 to 2015", (2010, 2015)),
    ("rulings on bail", (None, None)),
])
def test_years_for_judgments(text, years):
    dates = read_dates(text, TODAY)
    assert (dates.year_from, dates.year_to) == years


def test_the_rest_has_no_dates_left():
    assert " ".join(read_dates("was IPC 302 in force on 1 July 2024?", TODAY).rest.split()) == "was IPC 302 in force ?"
