from __future__ import annotations

import time

from bharat_law.query.textdiff import diff


def parts(old, new):
    return [(p.op, p.text) for p in diff(old, new)]


def test_what_was_added_and_removed():
    assert parts("shall be punished with death or fine", "shall be punished with death or imprisonment and fine") == [
        ("same", "shall be punished with death or"), ("added", "imprisonment and"), ("same", "fine")]
    assert parts("ten years simple", "seven years simple") == [("removed", "ten"), ("added", "seven"), ("same", "years simple")]


def test_brackets_footnote_marks_case_and_punctuation_are_no_change():
    assert parts("with death, or [imprisonment for life], and", "with death or 12[Imprisonment for life] and") == [
        ("same", "with death or 12[Imprisonment for life] and")]


def test_a_section_number_or_an_amount_is_a_change():
    assert ("removed", "302") in parts("under section 302 or", "under section 304 or")


def test_both_texts_can_be_put_together_again():
    old, new = "a b c d e f g", "a x c d y f g h"
    found = diff(old, new)
    assert " ".join(p.text for p in found if p.op != "added") == old
    assert " ".join(p.text for p in found if p.op != "removed") == new


def test_long_texts_stay_fast():
    old = " ".join(f"word{i % 700} of the section" for i in range(1500))
    started = time.perf_counter()
    assert diff(old, old.replace("word7 ", "other ")) == ()  # too long for a useful comparison
    assert time.perf_counter() - started < .5
