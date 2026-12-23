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
    ("since 1 July 2024", None),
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
    ("since 2018", "changed on 1 July 2024"),
    ("from 2020", "changed on 1 July 2024"),
    ("between 2020 and 2025", "changed on 1 July 2024"),
    ("after 2030", "future"),
    ("on 30/6", "with its year"),
    ("on 30 June", "with its year"),
    ("in the 1970s", "changed on 1 April 1974"),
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


@pytest.mark.parametrize(("text", "day"), [
    ("Was IPC 302 in force on 30/06/24?", date(2024, 6, 30)),
    ("until 1 July 2024", date(2024, 6, 30)),  # the last day of the old law
    ("till 30 June 2024", date(2024, 6, 29)),
    ("until 2020", date(2020, 12, 31)),
    ("theft before the BNS came into force", date(2024, 6, 30)),
])
def test_days_the_review_found_misread(text, day):
    assert read_dates(text, TODAY).as_of(TODAY) == (day, None)


def test_a_short_year_that_could_be_two_centuries_is_not_guessed():
    assert "year in full" in read_dates("on 30/06/75", TODAY).problem


@pytest.mark.parametrize("text", ["laws enacted in December 2023", "how did section 438 CrPC change in 2018", "amended on 21 April 2018",
                                  "sections inserted by the amendment of 2013"])
def test_the_date_of_an_event_is_not_the_day_whose_law_is_asked(text):
    dates = read_dates(text, TODAY)
    assert dates.as_of(TODAY)[0] is None and (dates.event or not dates.phrases)


@pytest.mark.parametrize("text", ["my client, born on 12/03/2009, stole a phone", "Date of birth: 12 March 2009. Can he get bail?", "DOB 12.03.2009, charged with theft",
                                  "date of birth is 12-3-2009", "the accused was born in 2009", "a boy born on 12 March"])
def test_a_day_of_birth_is_not_the_day_whose_law_is_asked(text):
    dates = read_dates(text, TODAY)
    assert dates.as_of(TODAY) == (None, None) and dates.event  # the user is told that it was not used
    assert "2009" not in dates.rest and "March" not in dates.rest


def test_a_day_of_birth_does_not_hide_the_day_of_the_offence():
    dates = read_dates("a boy born on 12/03/2009 stole a phone on 5 August 2024", TODAY)
    assert dates.as_of(TODAY) == (date(2024, 8, 5), None) and not dates.event


def test_the_words_around_a_commencement_go_with_it():
    assert read_dates("Does BNS 103 apply to an offence committed before the BNS came into force?", TODAY).topic == \
        "Does BNS 103 apply to an offence committed?"


@pytest.mark.parametrize(("text", "day"), [
    ("in 06/2024", date(2024, 6, 30)),
    ("on 20240630", date(2024, 6, 30)),
    ("on 2024/06/30", date(2024, 6, 30)),
    ("in the 1980s", date(1989, 12, 31)),
    ("between 2010 and 2015", date(2015, 12, 31)),  # the Acts did not change within it
])
def test_forms_the_second_review_found_unread(text, day):
    assert read_dates(text, TODAY).as_of(TODAY) == (day, None)


def test_an_act_that_only_stands_for_a_date_is_not_named():
    assert "BNS" not in read_dates("what was section 302 before the BNS", TODAY).rest
