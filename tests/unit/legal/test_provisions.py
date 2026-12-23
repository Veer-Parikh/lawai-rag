from __future__ import annotations

from bharat_law.legal.provisions import heading_mismatches, parse_sections, split_act

INDIA_CODE_PAGES = [
    # Arrangement of sections: numbered lines with no bodies, must be ignored.
    "ARRANGEMENT OF SECTIONS\n1. Short title.\n2. Definitions.\n3. Evidence.\n4. Burden.\n5. Proof.\n6. Facts.",
    ("1. Short title. –– This Act may be called the Example Evidence Act. It extends to the whole of India.\n"
    "2. Definitions. –– In this Act, unless there is anything repugnant in the subject or context, "
    "the following words have the meanings given.\n"
    "3. Evidence may be given of facts in issue. –– Evidence may be given in any suit or proceeding.\n"
    "1. Subs. by Act 4 of 1938, s. 2, for certain words.\n"),
    ("4. Burden of proof. –– Whoever desires any Court to give judgment as to any legal right must prove it.\n"
    "2[4A. Presumption as to dowry death. –– When the question is whether a person has committed it.]\n"
    "5. Proof of facts. –– All facts may be proved by oral evidence.\n"
    "6. Facts which are the occasion of facts in issue. –– Facts which are the occasion are relevant.\n"),
]

GAZETTE_PAGES = [
    ("THE BHARATIYA EXAMPLE SANHITA, 2023\n"
    "Short title. 1. (1) This Sanhita may be called the Bharatiya Example Sanhita.\n"
    "Definitions 2. In this Sanhita, unless the context otherwise requires,–– (1) act denotes a series.\n"
    "Murder. 3. Except in the cases hereinafter excepted, culpable homicide is murder.\n"),
    ("2 THE GAZETTE OF INDIA EXTRAORDINARY [Part II—\n"
    "Punishment 4.(1) Whoever commits murder shall be punished with death or imprisonment\n"
    "for murder. for life, and shall also be liable to fine.\n"
    "Causing death 5.(1) Whoever causes death of any person by doing any rash or negligent act.\n"
    "Theft. 6. Whoever, intending to take dishonestly any movable property commits theft.\n"),
]


def test_india_code_layout_skips_contents_and_footnotes():
    sections = parse_sections(INDIA_CODE_PAGES)

    assert [s.number for s in sections] == ["1", "2", "3", "4", "4A", "5", "6"]
    assert sections[0].heading == "Short title"
    assert sections[4].heading == "Presumption as to dowry death"
    assert "Subs. by Act" not in sections[2].text
    assert sections[3].page == 3


def test_gazette_layout_with_interleaved_marginal_notes():
    sections = parse_sections(GAZETTE_PAGES)

    assert [s.number for s in sections] == ["1", "2", "3", "4", "5", "6"]
    assert sections[2].heading == "Murder"
    assert sections[3].text.startswith("(1) Whoever commits murder")
    # The marginal-note prefix of the next line must not leak into this section.
    assert "Causing death" not in sections[3].text


def test_text_without_sections_returns_nothing():
    assert parse_sections(["A press release about the new criminal laws.", "No numbered sections."]) == []


def test_bracketed_section_start_is_found():
    # The amendment footnote number sits on its own line: "6\n[4. Penalty for demanding dowry.—..."
    pages = [("1. Short title.—This Act may be called the Example Act.\n2. Definition.—In this Act dowry means property.\n"
             "3. Penalty for giving.—Whoever gives dowry shall be punished.\n6\n[4. Penalty for demanding.—Whoever demands "
             "dowry shall be punished.]\n5. Agreement to be void.—Any agreement shall be void.\n")]
    assert [s.number for s in parse_sections(pages)] == ["1", "2", "3", "4", "5"]


def test_text_on_the_gazette_header_line_is_kept():
    pages = [GAZETTE_PAGES[0], GAZETTE_PAGES[1].replace(
        "2 THE GAZETTE OF INDIA EXTRAORDINARY [Part II—\n",
        "2 THE GAZETTE OF INDIA EXTRAORDINARY [Part II— _________ ________ ______(2) Nothing in this section applies\n"
        "to a mistake.\n")]
    murder = next(s for s in parse_sections(pages) if s.number == "3")
    assert "(2) Nothing in this section applies to a mistake." in murder.text and "GAZETTE" not in murder.text


def test_schedule_is_not_part_of_the_last_section():
    toc = "ARRANGEMENT OF SECTIONS\n1. Short title.\nTHE FIRST SCHEDULE"
    schedule = "THE FIRST SCHEDULE\nCLASSIFICATION OF OFFENCES\n103 Murder Cognizable"
    act = split_act([toc, *INDIA_CODE_PAGES[1:], schedule, "THE SECOND SCHEDULE\nFORMS"])
    assert act.schedules == [(4, schedule), (5, "THE SECOND SCHEDULE\nFORMS")]
    assert act.sections[-1].number == "6" and "CLASSIFICATION" not in act.sections[-1].text


def test_schedule_starting_mid_page_is_cut_there():
    act = split_act([*INDIA_CODE_PAGES[:2], INDIA_CODE_PAGES[2] + "[THE SCHEDULE\nForm A"])
    assert act.schedules == [(3, "[THE SCHEDULE\nForm A")] and "Form A" not in act.sections[-1].text


def test_act_without_extras():
    act = split_act(INDIA_CODE_PAGES)
    assert (act.schedules, act.reasons, act.preamble) == ([], [], None)


def test_preamble_and_statement_of_reasons_are_told_apart_from_the_law():
    title = "THE EXAMPLE ACT, 2020\nACT NO. 1 OF 2020\nAn Act to give an example.\nBE it enacted by Parliament as follows:—\n"
    reasons = "STATEMENT OF OBJECTS AND REASONS\nThe law was old. It is replaced."
    act = split_act([INDIA_CODE_PAGES[0], title + INDIA_CODE_PAGES[1], INDIA_CODE_PAGES[2], reasons, "New Delhi"])
    assert act.preamble == (2, title.strip())
    assert act.reasons == [(4, reasons), (5, "New Delhi")]
    assert "replaced" not in act.sections[-1].text and act.sections[0].page == 2


def test_an_explanation_is_not_a_section():
    # BNS 1(5): "Explanation 2.—" beat the real section 2, so the definitions were filed under section 1.
    pages = [("1. Short title.—(1) This Act applies to offences.\nExplanation 1.—In this section, offence means an act.\n"
              "Explanation 2.—" + "Whatever is expressed by letters is included. " * 80 + "\n"
              "2. Definitions.—In this Act, animal means a living creature.\n3. General.—Every definition applies.\n"
              "4. Punishments.—The punishments are these.\n5. Commutation.—The Government may commute.\n")]
    sections = parse_sections(pages)
    assert [s.number for s in sections] == ["1", "2", "3", "4", "5"]
    assert sections[1].text.startswith("In this Act, animal")


def test_numbers_in_the_contents_never_stand_in_for_sections():
    # CPC: the Orders and rules listed after the sections in the contents chained into the body.
    toc = "ARRANGEMENT OF SECTIONS\n" + "\n".join(f"{n}. Heading {n}." for n in range(1, 13))
    rules = "ORDER I\n" + "\n".join(f"{n}. Rule {n} " + "about parties to suits " * 30 for n in range(1, 13))
    body = ("THE CODE, 1908\nIt is hereby enacted as follows:—\n"
            + "\n".join(f"{n}. Heading {n}.—Text of section {n}." for n in range(1, 13)))
    assert [s.text for s in parse_sections([toc, rules, body])] == [f"Text of section {n}." for n in range(1, 13)]


def test_gazette_marginal_notes_masthead_and_signature_are_dropped():
    header = "Sec. 1] THE GAZETTE OF INDIA EXTRAORDINARY 2 ________ ________"
    first = ("THE EXAMPLE SANHITA, 2023\nAn Act to give an example.\nBE it enacted by Parliament as follows:––\n"
             "1. (1) This Act may be called the Example Sanhita, 2023, and it extends to the whole of India.\n"
             "Short title\nand extent.\nvlk/kkj.k\nEXTRAORDINARY\nREGISTERED NO. DL—(N)04\n"
             "The following Act of Parliament received the assent of the President on the 25th December, 2023")
    second = ("2. In this Sanhita, unless the context otherwise requires, act denotes a series and the meaning of this\n"
              "section.\n3. Whoever causes death with the intention of causing death commits murder, except in the cases\n"
              "4. Whoever commits murder shall be punished with\n(a) death; or\n(b) fine.\n"
              "5. Whoever commits theft shall be punished with imprisonment for a term which may extend to one year.\n"
              "Definitions.\nMurder.\nPunishment\nfor murder.\n45 of 1860.\n—————\nA. SINGH,\n"
              "Joint Secretary & Legislative Counsel to the Govt. of India.\n" + header)
    act = split_act([first, second])
    assert [s.number for s in act.sections] == ["1", "2", "3", "4", "5"]
    texts = {s.number: s.text for s in act.sections}
    assert texts["1"].endswith("extends to the whole of India.") and texts["2"].endswith("the meaning of this section.")
    assert texts["4"].endswith("(a) death; or (b) fine.") and texts["5"].endswith("extend to one year.")


def test_headings_are_checked_against_the_contents():
    toc = "ARRANGEMENT OF SECTIONS\n" + "\n".join(f"{n}. Heading {'abcdefgh'[n]} words." for n in range(1, 8))
    enacted = "THE ACT\nBE it enacted by Parliament as follows:—\n"
    good = enacted + "\n".join(f"{n}. Heading {'abcdefgh'[n]} words.—Text {n}." for n in range(1, 8))
    bad = enacted + "\n".join(f"{n}. Other matter entirely.—Text {n}." for n in range(1, 8))
    assert heading_mismatches([toc, good], parse_sections([toc, good])) == (7, [])
    assert heading_mismatches([toc, bad], parse_sections([toc, bad])) == (7, [str(n) for n in range(1, 8)])


def test_awkward_section_starts_are_found():
    # Real cases: BNS 255, IEA 145 (footnote mark glued on), Constitution 368, JJ 61 and 86, CrPC 352, BNSS 237.
    pages = [("142. Leading questions.—They must not be asked.\n143. When asked.—They may be asked.\n"
             "144. Evidence in writing.—Any witness may be asked.\n1145. Cross-examination in writing.––A witness may be.\n"
             "146.—Public servant disobeying direction.—Whoever disobeys.\n147. 1[Power of Parliament to amend].—2[Parliament may.]\n"
             "148.\n2\n[Procedure for disposal].—(1) Before issuing an order.\n[149 Classification of offences.—(1) Where an act.\n"
             "150. Certain Judges not to try.—No Judge shall try.\n151. Words in charge taken in sense of law.—In every charge.\n"
             "1. Certain words omitted by Act 3 of 1951.\n152. Words “of India” omitted.\n")]
    sections = parse_sections(pages)
    assert [s.number for s in sections] == [str(n) for n in range(142, 152)]
    headings = {s.number: s.heading for s in sections}
    assert headings["147"] == "Power of Parliament to amend" and headings["148"] == "Procedure for disposal"
    assert headings["146"] == "Public servant disobeying direction" and headings["150"] == "Certain Judges not to try"


def test_footnote_mark_glued_to_a_two_digit_section():
    # CPC: "392. Public charities" is footnote mark 3 on section 92.
    pages = ["\n".join(f"{n}. Heading {n}.—Text of section." for n in (88, 89, 90, 91)) +
             "\n392. Public charities.—(1) In the case of a trust.\n93. Exercise of powers.—The powers may be used."]
    assert [s.number for s in parse_sections(pages)] == ["88", "89", "90", "91", "92", "93"]


def test_a_real_three_digit_section_is_never_read_as_a_footnote_mark():
    # IPC: "135. Abetment of desertion" must not become section 35.
    toc = [f"{n}. Heading {n}." for n in range(1, 161)]
    body = [f"{n}. Heading {n}.—Text of section {n} which is reasonably long." for n in range(1, 161)]
    sections = parse_sections(["\n".join(toc), "\n".join(body)])
    assert [s.number for s in sections] == [str(n) for n in range(1, 161)]
    assert all(s.text.startswith(f"Text of section {s.number} ") for s in sections)


# -- State amendments, "105-I", footnotes: the India Code copies print them between the sections --------------------------------------------

CONTENTS = ("THE EXAMPLE CODE, 1973\nARRANGEMENT OF SECTIONS\n1. Short title.\n2. “Court”.\n3. Power to investigate.\n4. Procedure.\n5. Fine in lieu.\n5H. Forfeiture.\n"
            "5-I. Fine in lieu of forfeiture.\n5J. Notice.\n6. Revision.\n7. Saving.\n")
BODY = ("BE it enacted by Parliament as follows:—\n1. Short title.—This Act may be called the Example Code.\n2. “Court”.—The word “Court” denotes a Judge.\n"
        "3. Power to investigate.—(1) Any officer may investigate.\n(3) Any Magistrate may order such an investigation.\nSTATE AMENDMENT\nMaharashtra\n"
        "Amendment of section 3.—In section 3 of the Code, in its application to the State of Maharashtra, after sub-section (3), the following provisos shall be added:—\n"
        "“Provided that no Magistrate shall order an investigation against a public servant except with sanction” and so on at such length that it beats the law itself.\n"
        "[Vide Maharashtra Act 33 of 2016, s. 2.]\nGujarat\nAfter section 3, the following section shall be inserted, namely:—\n3A. Snatching.—Whoever commits snatching shall be punished.\n"
        "[Vide Gujarat Act 6 of 2019, s. 2.]\n4. Procedure.—(1) The officer shall proceed to the spot.\n5. Fine in lieu.—The court may impose a fine.\n"
        "5H. Forfeiture.—The property shall stand forfeited.\n5-I. Fine in lieu of forfeiture.—(1) Where the Court makes a declaration it may give an option.\n5J. Notice.—A notice shall be served.\n"
        "6. Revision.—The High Court may call for the record.\nSTATE AMENDMENTS\nOrissa\nAmendment of section 6.—For section 6, the following shall be substituted, namely:—\n"
        "6. Revision.—(1) The High Court, in cases of a value exceeding five lakhs rupees, and the District Court in any other case, may call for the record of any case.\n"
        "[Vide Orissa Act 14 of 2010, s. 2.]\n7. Saving.—Nothing here affects other laws.\n")


def test_what_a_state_changed_for_itself_never_stands_in_for_the_central_section():
    sections = {s.number: s for s in parse_sections([CONTENTS, BODY])}
    assert list(sections) == ["1", "2", "3", "4", "5", "5H", "5I", "5J", "6", "7"]  # 3A is a section of one State
    assert sections["3"].heading == "Power to investigate" and sections["3"].text.startswith("(1) Any officer may investigate.")
    assert sections["6"].text.startswith("The High Court may call for the record.")
    assert "STATE AMENDMENT" in sections["3"].text  # nothing is lost: it stays behind the section it changes


def test_a_section_printed_with_a_hyphen_is_found():
    sections = {s.number: s for s in parse_sections([CONTENTS, BODY])}
    assert sections["5I"].heading == "Fine in lieu of forfeiture" and "option" not in sections["5H"].text


def test_footnotes_are_left_out_with_all_their_lines():
    page = ("1. Short title.—This Act may be called the Example Act.\n2. Statements of the dead.—Such statements are relevant.\n3. Welfare.—The State shall promote welfare.\n"
            "4. Rules.—Rules may be made.\n5. Saving.—Nothing here affects other laws.\n"
            "1. Cf. the Indian Penal Code (45 of 1860), Explanation 4 to s. 108.\n2. Art. 38 renumbered as cl. (1) by the Constitution (Forty-fourth Amendment) Act, 1978,\ns. 9 (w.e.f.\n20-6-1979).\n"
            "3. Clause (a) omitted by Act 34 of 2019, s. 95 and the Fifth Sch. (w.e.f. 31-10-2019).\n4. The word “or” omitted by Act 25 of 2005, s. 2.")
    sections = parse_sections([page])
    assert [s.number for s in sections] == ["1", "2", "3", "4", "5"]
    assert sections[-1].text == "Nothing here affects other laws."


def test_a_line_of_law_after_a_footnote_is_kept():
    page = ("1. Short title.—This Act may be called the Example Act.\n2. Penalty.—Whoever takes dowry shall be punished\n1. Subs. by Act 43 of 1986, s. 3.\nwith imprisonment for five years.\n"
            "3. Rules.—Rules may be made.\n4. Bail.—Offences are not bailable.\n5. Saving.—Nothing here affects other laws.")
    assert parse_sections([page])[1].text == "Whoever takes dowry shall be punished with imprisonment for five years."


def test_a_footnote_about_a_ruling_is_kept():
    page = ("1. Short title.—This Act may be called the Example Act.\n2. Commission.—There shall be a Commission.\n1. Ins. by the Ninety-ninth Amendment Act, 2014, s. 3. This\n"
            "amendment has been struck down by the Supreme Court in the case of A and another\nvs. Union of India.\n3. Rules.—Rules may be made.\n4. Bail.—No bail.\n5. Saving.—None.")
    assert "struck down by the Supreme Court" in parse_sections([page])[1].text


def test_a_star_between_the_footnote_mark_and_the_bracket():
    page = ("1. Short title.—This Act may be called the Example Act.\n2. Administration.—The President shall administer it.\n3*[2A. Local Legislatures.—Parliament may "
            "create a body.]\n3. Rules.—Rules may be made.\n4. Bail.—Offences are not bailable.\n5. Saving.—Nothing here affects other laws.")
    assert "2A" in [s.number for s in parse_sections([page])]
