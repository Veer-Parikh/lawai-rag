from __future__ import annotations

import time

import pytest

from bharat_law.query.citations import read_citations


@pytest.mark.parametrize(("question", "anchors"), [
    # bare numbers next to an Act
    ("new law equivalent of 498A IPC", ["act:IPC:s498A"]),
    ("What does BNS 103(2) say?", ["act:BNS:s103(2)"]),
    ("difference between theft in IPC 378 and BNS 303", ["act:IPC:s378", "act:BNS:s303"]),
    ("IPC section 378 and BNS section 303", ["act:IPC:s378", "act:BNS:s303"]),
    ("302 IPC 103 BNS", ["act:IPC:s302", "act:BNS:s103"]),
    ("302 vs 304 IPC", ["act:IPC:s302", "act:IPC:s304"]),
    ("IPC 302 vs 103 BNS", ["act:IPC:s302", "act:BNS:s103"]),
    ("302 and 304 of the IPC", ["act:IPC:s302", "act:IPC:s304"]),
    ("u/s 302/34 IPC", ["act:IPC:s302", "act:IPC:s34"]),
    ("corresponds to 65B Evidence Act?", ["act:IEA:s65B"]),
    ("u/s 304 I.P.C.", ["act:IPC:s304"]),
    ("Cr. P.C. 438", ["act:CrPC:s438"]),
    ("BNS 2023 section 103", ["act:BNS:s103"]),
    ("BNS s. 103", ["act:BNS:s103"]),  # not BNSS
    # any case, any spacing
    ("section 302 ipc", ["act:IPC:s302"]),
    ("what does section 65b evidence act require", ["act:IEA:s65B"]),
    ("IPC section 498a, cruelty", ["act:IPC:s498A"]),
    ("section 376ab ipc", ["act:IPC:s376AB"]),
    ("section 304 B IPC dowry death", ["act:IPC:s304B"]),
    ("section 106 (2) BNS", ["act:BNS:s106(2)"]),
    ("s 438 crpc", ["act:CrPC:s438"]),
    # the Act named elsewhere in the question
    ("Section 302: what is the punishment under the IPC?", ["act:IPC:s302"]),
    ("sections 299 to 301 IPC", ["act:IPC:s299", "act:IPC:s300", "act:IPC:s301"]),
    # articles
    ("Article 21 of the Constitution", ["act:COI:a21"]),
    ("does article 21 protect privacy", ["act:COI:a21"]),
    ("Article 21 and section 302 IPC", ["act:COI:a21", "act:IPC:s302"]),
    ("Articles 14 and 19(1)(a)", ["act:COI:a14", "act:COI:a19(1)(a)"]),
    # other central Acts
    ("Section 37 NDPS Act bail conditions", ["act:ndps-act-1985:s37"]),
    ("section 138 of the Negotiable Instruments Act", ["act:ni-act-1881:s138"]),
    ("s. 66A IT Act", ["act:it-act-2000:s66A"]),
    ("section 3 pocso", ["act:pocso-act-2012:s3"]),
    # numbers that are not sections
    ("FIR No. 123 IPC 420 cheating", ["act:IPC:s420"]),
    ("maximum jail in IPC, 10 years or more", []),
    ("under the IPC 2 people were convicted", []),
    ("the BNS replaced the IPC on 1/7/2024", []),
    ("offence on 10th IPC", []),
    ("what changed in the BNS 2023", []),
    ("Evidence Act 1872", []),
    ("7 years under the IPC", []),
    ("IPC 302 or 103 BNS", []),  # which Act does 302 or 103 belong to? never guessed
    ("section 302", []),
    ("section 302 in the IPC and the BNS", ["act:IPC:s302"]),
])
def test_sections_named_in_a_question(question, anchors):
    assert list(read_citations(question).anchors) == anchors


@pytest.mark.parametrize(("question", "unknown"), [
    ("Section 12 of the Bombay Prohibition Act", True),
    ("section 5 of the Foreigners Act and section 420 IPC", True),
    ("section 420 IPC", False),
    ("section 302 of this act", False),
    ("does section 302 say that you must act", False),
])
def test_a_section_of_an_act_we_do_not_know_is_noticed(question, unknown):
    assert read_citations(question).unknown_act is unknown


@pytest.mark.parametrize(("question", "anchors"), [
    ("ipc 498 a", ["act:IPC:s498A"]),
    ("IPC 120 b punishment", ["act:IPC:s120B"]),
    ("is crpc 41 a, notice, needed", ["act:CrPC:s41A"]),
    ("iea 65 b", ["act:IEA:s65B"]),
    ("BNS 111 old section", ["act:BNS:s111"]),
    ("IPC 45 of 1860", []),
    ("Act 45 of 1860 IPC", []),
    ("IPC 498A 406 506 34", ["act:IPC:s498A", "act:IPC:s406", "act:IPC:s506", "act:IPC:s34"]),
    ("section 302 IPC 10 years", ["act:IPC:s302"]),
    ("IPC 302 20 years", ["act:IPC:s302"]),
])
def test_references_the_review_found_misread(question, anchors):
    assert list(read_citations(question).anchors) == anchors


def test_a_letter_that_may_be_a_word_is_unsure():
    assert read_citations("ipc 498 a punishment").unsure and not read_citations("ipc 498a punishment").unsure


@pytest.mark.parametrize(("question", "section"), [
    ("section 304 a is bailable or not", "304"), ("is 304 a bailable", "304"), ("is section 304 a bailable or not", "304"), ("bail in 498 a case", "498"),
    ("498 a me bail kaise milegi", "498"), ("dhara 304 a me jamanat", "304"), ("\u0927\u093e\u0930\u093e 498 a \u092e\u0947\u0902 \u091c\u092e\u093e\u0928\u0924", "498"),
    ("fir under 304 a and 279", "304"), ("306 and 498 a acquittal", "498"), ("what is section 498 a punishment", "498"), ("section 41 a notice", "41"),
    ("what is ipc 498 a punishment", "498"), ("Section 304 A is bailable or not", "304"),
    ("is section 498 a in force", "498"), ("a fine of 500 a day in a 304 a case", "304")])
def test_a_letter_after_a_section_is_doubted_also_without_an_act(question, section):
    """304A is bailable, 304 is not."""
    read = read_citations(question)
    assert read.unsure and f"It is not clear whether section {section} or {section}A is meant." in read.notes


@pytest.mark.parametrize("question", [
    "is section 302 a bailable offence", "is 302 a non-bailable offence", "why is IPC 302 a grave offence", "a fine of 500 a day", "can 100 a month be ordered as maintenance",
    "convicted under IPC 302 a year ago", "arrested under section 379 a week before the trial", "Rs 200 a head", "in FIR no. 304 a witness turned hostile", "is 18 a minor", "under 18 a girl cannot consent",
    "section 304a bail", "is theft a bailable offence"])
def test_a_word_after_a_number_is_not_doubted(question):
    assert not any("is meant" in note for note in read_citations(question).notes)


def test_an_apostrophe_does_not_start_a_section():
    for question in ("he's 17, can he be tried as an adult", "my client's 498A case"):
        assert question.split("'s ")[1].split()[0].rstrip(",") in read_citations(question).numbers  # a number like any other
    assert read_citations("she's 16, is it rape under the BNS").anchors == ()
    assert read_citations("what does 's 302 IPC' mean").anchors == ("act:IPC:s302",)


@pytest.mark.parametrize(("question", "anchors"), [("ipc act 420", ["act:IPC:s420"]), ("CrPC Act, 1973 section 125", ["act:CrPC:s125"]), ("bns act 103 and 105", ["act:BNS:s103", "act:BNS:s105"]),
                                                   ("the IPC (Act 45 of 1860)", [])])
def test_act_after_the_short_name(question, anchors):
    assert list(read_citations(question).anchors) == anchors


@pytest.mark.parametrize(("question", "number"), [("bribe of 5 cr pc act punishment", "5"), ("fraud of 10 cr. pc act, which court", "10"), ("125 cr pc act maintenance", "125")])
def test_crores_and_the_code_are_not_confused(question, number):
    """PC Act is the usual short name of the Prevention of Corruption Act."""
    read = read_citations(question)
    assert read.unsure and f"It is not clear whether {number} crore or section {number} of the CrPC is meant." in read.notes


@pytest.mark.parametrize("question", ["section 125 cr pc act", "u/s 125 cr. p. c. act", "125 cr.p.c.", "125 cr.p.c. act", "125 crpc act", "125 cr pc", "cr pc act 125"])
def test_the_code_in_other_spellings_is_sure(question):
    read = read_citations(question)
    assert read.anchors == ("act:CrPC:s125",) and not read.unsure


def test_long_texts_are_read_in_reasonable_time():
    started = time.perf_counter()
    read_citations("1(1)" * 1000)
    assert time.perf_counter() - started < 1


# -- the second review: nothing may be dropped silently -----------------------------------------------------------------------------

@pytest.mark.parametrize(("question", "anchors"), [
    ("was IPC no. 497 in force", ["act:IPC:s497"]),
    ("is ipc302 in force", ["act:IPC:s302"]),
    ("is BNS106(2) in force", ["act:BNS:s106(2)"]),
    ("302IPC", ["act:IPC:s302"]),
    # sub-sections and clauses in words
    ("section 376 sub-section 3 IPC", ["act:IPC:s376(3)"]),
    ("section 376 IPC, sub-section (3)", ["act:IPC:s376(3)"]),
    ("is BNS 106 sub-section 2 in force", ["act:BNS:s106(2)"]),
    ("is sub-section (7) of section 103 BNS in force", ["act:BNS:s103(7)"]),
    ("clause (a) of sub-section (2) of section 106 BNS", ["act:BNS:s106(2)(a)"]),
    ("what does sub-section 3 say in the IPC", []),
    # the new Act named first
    ("In the BNS, section 302 IPC is replaced by which section?", ["act:IPC:s302"]),
    ("In BNSS, section 154 CrPC corresponds to which section?", ["act:CrPC:s154"]),
    ("Under the BNSS section 438 of the CrPC is now which section?", ["act:CrPC:s438"]),
    ("in BNSS section 438 CrPC", ["act:CrPC:s438"]),
    ("IPC 302 BNS", ["act:IPC:s302"]),
    ("IPC 302 in BNS", ["act:IPC:s302"]),
    ("IPC section 302 BNS equivalent", ["act:IPC:s302"]),
    ("IPC 302 and 304 in the BNS", ["act:IPC:s302", "act:IPC:s304"]),
    ("BNS section 103 IPC section 302", ["act:BNS:s103", "act:IPC:s302"]),
    ("IPC 302 POCSO", ["act:IPC:s302"]),
])
def test_references_the_second_review_found_misread(question, anchors):
    assert list(read_citations(question).anchors) == anchors


@pytest.mark.parametrize("question", ["BNS section 354 IPC equivalent", "BNSS section 438 CrPC equivalent", "BNS 302 IPC", "under IPC section 302 BNS"])
def test_a_number_between_two_acts_can_belong_to_either(question):
    read = read_citations(question)
    assert read.anchors == () and len(read.either) == 2


@pytest.mark.parametrize(("question", "sections"), [
    ("are sections 497-498 IPC in force", ["497", "498"]),
    ("IPC 107 to 109", ["107", "108", "109"]),
    ("CrPC 154-156 in BNSS", ["154", "155", "156"]),
    ("sections 302-34 IPC", ["302", "34"]),  # read with, not a range
    ("IPC 406-420-120B", ["406", "420", "120B"]),
])
def test_ranges_and_hyphens(question, sections):
    assert [a.rsplit(":s")[-1] for a in read_citations(question).anchors] == sections


def test_a_range_says_how_it_was_read():
    [note] = read_citations("sections 304-306 IPC").notes
    assert "304A" in note
    assert read_citations("sections 302, 304 and 306 IPC").notes == ()


@pytest.mark.parametrize("question", ["sections 100-300 IPC", "sections 304-304B IPC"])
def test_a_range_that_cannot_be_spelled_out_is_unsure(question):
    read = read_citations(question)
    assert read.unsure and len(read.anchors) == 2 and read.notes


@pytest.mark.parametrize(("question", "numbers"), [
    ("section 302 IPC", ()),
    ("Indian Penal Code, 1860, section 302", ()),
    ("IPC 302 or 103 BNS", ("302", "103")),
    ("section 302 IPC 10 years", ("10",)),
    ("BNS 103 in Q1 2024", ("Q1", "2024")),
    ("BNS 2024 section 103", ("2024",)),
    ("498aIPC", ("498aIPC",)),
])
def test_numbers_that_were_not_read_are_reported(question, numbers):
    assert read_citations(question).numbers == numbers


@pytest.mark.parametrize("question", ["is the CrPC 1898 in force", "is section 144 CrPC 1898 in force", "section 144 of the CrPC of 1898",
                                      "the 1898 CrPC section 144", "prevention of corruption act 1947 section 5", "JJ act 2000 section 20"])
def test_an_earlier_act_of_the_same_name_is_not_ours(question):
    read = read_citations(question)
    assert read.anchors == () and read.acts == () and read.unknown_act
    assert "covered here is of" in " ".join(read.notes)


@pytest.mark.parametrize("question", ["CrPC 1973 section 144", "Act: CrPC, 1974, s. 144", "Constitution of India 1950 article 21", "NDPS Act, 1985 section 37"])
def test_the_year_of_our_act_is_no_obstacle(question):
    read = read_citations(question)
    assert len(read.anchors) == 1 and not read.unknown_act and read.numbers == ()


def test_a_small_number_after_a_hyphen_may_be_a_sub_section():
    read = read_citations("is BNS 106-2 in force")
    assert read.anchors == ("act:BNS:s106",) and read.unsure and "106(2)" in read.notes[0]
