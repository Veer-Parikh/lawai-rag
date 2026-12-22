from __future__ import annotations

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
    ("sections 299 to 304 IPC", ["act:IPC:s299", "act:IPC:s304"]),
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
