from __future__ import annotations

from bharat_law.legal.provisions import parse_sections, split_schedules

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
    body, tail = split_schedules([toc, *INDIA_CODE_PAGES[1:], schedule, "THE SECOND SCHEDULE\nFORMS"])
    assert tail == [(4, schedule), (5, "THE SECOND SCHEDULE\nFORMS")]
    assert "CLASSIFICATION" not in parse_sections(body)[-1].text


def test_schedule_starting_mid_page_is_cut_there():
    body, tail = split_schedules([*INDIA_CODE_PAGES[:2], INDIA_CODE_PAGES[2] + "[THE SCHEDULE\nForm A"])
    assert body[-1] == INDIA_CODE_PAGES[2] and tail == [(3, "[THE SCHEDULE\nForm A")]


def test_act_without_schedules_is_unchanged():
    assert split_schedules(INDIA_CODE_PAGES) == (INDIA_CODE_PAGES, [])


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
