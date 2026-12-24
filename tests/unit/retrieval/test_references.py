from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime

import pytest

from bharat_law.ingest.documents import DocumentRecord, document_registry
from bharat_law.retrieval.references import Citer
from bharat_law.retrieval.types import Answer, Evidence, Statement

PAGES = {
    "gazette:bns": ["ARRANGEMENT OF SECTIONS 101. Murder.",
                    "101. Except in the cases hereinafter excepted, culpable homicide is murder.\n" +
                    "Exception 4.\u2014Culpable homicide is not murder if it is committed without premeditation in a sudden\nfight in the heat of passion."],
    "sc:1": ["HEADNOTE. A fight broke out.", "1. The appellant was convicted.\n2. The incident took place in a sudden fight over water.\n3. We allow the appeal."],
    "lci:1": ["Cover", "Contents", "The Commission recommends that sedition be retained."],
}
RECORDS: dict[str, dict] = {
    "gazette:bns": {"tier": "t0", "authority": "gazette", "doc_type": "act", "title": "The Bharatiya Nyaya Sanhita, 2023 (No. 45 of 2023), Gazette of India",
                        "source_url": "https://egazette.gov.in/WriteReadData/2023/250883.pdf", "publisher": "Controller of Publications", "publication_date": date(2023, 12, 25)},
    "sc:1": {"tier": "t3", "authority": "judgment", "doc_type": "judgment", "title": "A. KUMAR versus STATE OF KARNATAKA", "court": "Supreme Court of India",
                 "source_url": "https://example.org/2012/english.tar", "raw_member": "2012_6_592_610_EN.pdf", "publisher": "Supreme Court of India",
                 "decision_date": date(2012, 7, 24), "citation": "[2012] 6 S.C.R. 592", "case_id": "2012 INSC 303"},
    "lci:1": {"tier": "t2", "authority": "explanatory", "doc_type": "report", "title": "Law Commission of India, Report No. 279", "publisher": "Law Commission of India",
                  "source_url": "https://example.org/279.pdf", "publication_date": date(2023, 4, 17)},
}


@pytest.fixture
def citer(settings):
    registry = document_registry(settings)
    for doc_id, values in RECORDS.items():
        path = f"{doc_id.replace(':', '_')}.txt"
        settings.paths.normalized_dir.mkdir(parents=True, exist_ok=True)
        (settings.paths.normalized_dir / path).write_bytes("\f".join(PAGES[doc_id]).encode("utf-8"))
        record = DocumentRecord(doc_id=doc_id, domain="criminal", licence="official text", retrieved_at=datetime(2026, 12, 22, tzinfo=UTC), sha256="0" * 64,
                                raw_path="x", text_path=path, **values)
        registry.upsert(record)
    return Citer(settings)


def item(anchor, doc_id, text, *, passages=(), places=(), status="in_force") -> Evidence:
    return Evidence(anchor=anchor, title="", text=text, doc_id=doc_id, authority="", status=status, score=.9, tokens=1, passages=passages, places=places)


LAW = "Except in the cases hereinafter excepted, culpable homicide is murder. Exception 4.\u2014Culpable homicide is not murder if it is committed " \
      "without premeditation in a sudden fight in the heat of passion."
EXCEPTION = LAW.split("murder. ", 1)[1]


def test_a_section_is_cited_with_its_act_its_source_and_the_page(citer):
    cited = citer.cite([item("act:BNS:s101", "gazette:bns", LAW, passages=(EXCEPTION,), places=("act:BNS:s101:exc4",))], "killed in a sudden fight")
    citation, = cited.citations
    assert (citation.number, citation.kind, citation.label) == (1, "statute", "BNS s. 101, Exception 4")
    assert citation.text == "Bharatiya Nyaya Sanhita, 2023 (Act No. 45 of 2023), s. 101, Exception 4"
    assert citation.quote == EXCEPTION and citation.page == 2
    assert citation.url == "https://egazette.gov.in/WriteReadData/2023/250883.pdf" and citation.source == "Controller of Publications"
    assert (citation.issued_on, citation.retrieved_on) == (date(2023, 12, 25), date(2026, 12, 22))
    assert cited.evidence[0].citation == 1 and cited.warnings == ()


def test_a_judgment_is_cited_with_the_paragraph_of_the_quote_not_of_the_passage(citer):
    text = " ".join(PAGES["sc:1"][1].split())
    citation, = citer.cite([item("sc:1:p1", "sc:1", text, passages=(text,), places=("sc:1:p1",), status="judgment")], "sudden fight").citations
    assert citation.quote == "The incident took place in a sudden fight over water."
    assert citation.label == "A. KUMAR v. STATE OF KARNATAKA, [2012] 6 S.C.R. 592, para 2"
    assert citation.text == "A. KUMAR v. STATE OF KARNATAKA, [2012] 6 S.C.R. 592, 2012 INSC 303 (Supreme Court of India, 24 July 2012), para 2"
    assert (citation.kind, citation.page, citation.file) == ("judgment", 2, "2012_6_592_610_EN.pdf")


def test_a_high_court_judgment_is_cited_with_its_court(citer, settings):
    """It has no citation of a law report. Without the court the label would not say whose word it is. What comes before a heading is the court's own."""
    path, quote = "hc_1.txt", "The fight was sudden and nobody had planned it."
    (settings.paths.normalized_dir / path).write_bytes(f"1. Facts.\n2. {quote}\n3. Bail is granted.\fORDINARY ORIGINAL JURISDICTION: the rule is quoted.".encode())
    document_registry(settings).upsert(DocumentRecord(
        doc_id="hc:1", tier="t4", authority="judgment", doc_type="judgment", domain="other", licence="CC-BY-4.0", retrieved_at=datetime(2026, 12, 22, tzinfo=UTC), sha256="0" * 64,
        raw_path="x", text_path=path, title="BAIL APPLN./223/2024 of N. KHAN Vs THE STATE (GNCT OF DELHI)", court="High Court of Delhi", case_id="BAIL APPLN./223/2024",
        source_url="https://example.org/data.tar", publisher="High Courts of India", decision_date=date(2025, 8, 25)))
    citation, = citer.cite([item("hc:1:p2", "hc:1", quote, passages=(quote,), places=("hc:1:p2",), status="judgment")], "sudden fight").citations
    assert citation.label == "N. KHAN v. THE STATE (GNCT OF DELHI), BAIL APPLN./223/2024, High Court of Delhi, para 2"
    assert citation.text == "N. KHAN v. THE STATE (GNCT OF DELHI), BAIL APPLN./223/2024 (High Court of Delhi, 25 August 2025), para 2"


def test_a_judgment_known_only_by_its_file_is_not_named_twice(citer, settings):
    document_registry(settings).upsert(DocumentRecord(
        doc_id="hc:2", tier="t4", authority="judgment", doc_type="judgment", domain="other", licence="CC-BY-4.0", retrieved_at=datetime(2026, 12, 22, tzinfo=UTC), sha256="0" * 64,
        raw_path="x", title="DLHC010000312025_1_2025-08-19", court="High Court of Delhi", case_id="DLHC010000312025_1_2025-08-19", source_url="https://example.org/data.tar",
        publisher="High Courts of India", decision_date=date(2025, 8, 19)))
    citation, = citer.cite([item("hc:2:p2", "hc:2", "Bail is granted.", status="judgment")], "bail").citations
    assert citation.label == "DLHC010000312025_1_2025-08-19, High Court of Delhi"


def test_a_report_is_cited_by_page(citer):
    citation, = citer.cite([item("doc:lci:1:p3", "lci:1", PAGES["lci:1"][2], status="explanatory")], "sedition").citations
    assert citation.label == "Law Commission of India, Report No. 279, p. 3 of the PDF" and citation.kind == "explanatory"


def test_a_long_quote_is_cut_at_a_word_and_stays_verbatim(citer):
    text = "Whoever " + "commits murder and " * 60 + "ends."
    quote = citer.cite([item("act:BNS:s103", "gazette:bns", text)], "murder").citations[0].quote
    assert quote.endswith(" \u2026") and len(quote) <= 320 and quote.removesuffix(" \u2026") in text


def test_a_quote_comes_from_what_is_shown(citer):
    shown = f"{LAW.split('. ')[0]}. \u2026"  # the exception was trimmed away
    citation, = citer.cite([item("act:BNS:s101", "gazette:bns", shown, passages=(EXCEPTION,), places=("act:BNS:s101:exc4",))], "sudden fight").citations
    assert citation.quote in shown and citation.label == "BNS s. 101"


def test_a_page_is_only_given_when_it_is_certain(citer):
    twice, = citer.cite([item("act:BNS:s101", "gazette:bns", "Murder.")], "murder").citations
    absent, = citer.cite([item("act:BNS:s101", "gazette:bns", "These words are not in the copy at all, not on any page.")], "murder").citations
    assert twice.page is None and absent.page is None


def test_a_missing_record_is_said_not_hidden(citer):
    cited = citer.cite([item("act:BNSS:s35", "gazette:bnss", "Any police officer may arrest.")], "arrest")
    assert cited.citations[0].url is None and cited.citations[0].label == "BNSS s. 35"
    assert cited.warnings == ("No source record for BNSS s. 35: publisher and link are not shown.",)


def test_statements_of_an_instant_answer_point_to_numbers(citer):
    answer = Answer("status", (Statement("In force since 1 July 2024.", ("act:BNS:s101", "Notification S.O. 850(E), 23 February 2024")),
                               Statement("Corresponds.", ("crosswalk:ipc-300-to-bns-101", "act:BNS:s101(1)")),
                               Statement("Struck down.", ("sc:1",)), Statement("Repealed.", ("act:BNS:s358", ""))))
    cited = citer.cite([item("act:BNS:s101", "gazette:bns", LAW)], "status", answer)
    assert [s.citations for s in cited.answer.statements] == [(1, 2), (3, 1), (4,), (5,)]
    _law, notification, table, ruling, repeal = cited.citations
    assert [c.number for c in cited.citations] == [1, 2, 3, 4, 5]
    assert (notification.kind, notification.label, notification.issued_on) == ("instrument", "Notification S.O. 850(E), 23 February 2024", date(2024, 2, 23))
    assert table.kind == "mapping_table" and "Judicial Academy" in table.source and table.url.startswith("https://")
    assert ruling.label == "A. KUMAR v. STATE OF KARNATAKA, [2012] 6 S.C.R. 592" and ruling.quote == ""
    assert (repeal.kind, repeal.label) == ("statute", "BNS s. 358")


def test_without_a_registry_there_are_still_labels(settings):
    cited = Citer(settings).cite([item("act:BNS:s101", "gazette:bns", LAW)], "murder")
    assert cited.citations[0].label == "BNS s. 101" and cited.warnings
    assert not (settings.paths.state_dir / "documents.sqlite3").exists()  # reading must not create an empty registry


def test_the_mark_of_a_footnote_does_not_hide_the_page(citer, settings):
    """The chunks leave out the numbers of footnotes: "2[imprisonment for life]" in the PDF is "[imprisonment for life]" there."""
    (settings.paths.normalized_dir / "gazette_bns.txt").write_bytes(b"Contents\f302. Whoever commits murder shall be punished with death, or \n2\n[imprisonment for life].")
    citation, = citer.cite([item("act:BNS:s103", "gazette:bns", "Whoever commits murder shall be punished with death, or [imprisonment for life].")], "murder").citations
    assert citation.page == 2


@pytest.mark.parametrize(("cut", "page"), [(95, 2), (23, 3)])
def test_a_quote_that_runs_over_a_page_break(citer, settings, cut, page):
    words = "The conditions of bail must not be so onerous that they make the order granting bail quite useless to the accused person"
    first, second = words[:cut], words[cut:]
    (settings.paths.normalized_dir / "sc_1.txt").write_bytes(f"Headnote\f{first}\fSUPREME COURT REPORTS [2012] 6 S.C.R. as printed {second} at all.".encode())
    citation, = citer.cite([item("sc:1:pg2", "sc:1", f"{words} at all.", status="judgment")], "bail").citations
    assert citation.page == page  # the one with most of its words


def test_schedules_and_acts_outside_the_registry(citer):
    form = replace(item("act:BNSS:sch:pg196", "gazette:x", "FORM No. 7 ORDER OF ATTACHMENT"), title="Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS) \u203a Schedules")
    other = replace(item("act:it-act-2000:s66C", "indiacode:it", "Whoever, fraudulently"), title="The Information Technology Act, 2000 \u203a Section 66C. Punishment for identity theft")
    article = replace(item("act:COI:a21", "indiacode:coi", "No person"), title="The Constitution of India \u203a Article 21. Protection of life")
    schedule, section, right = citer.cite([form, other, article], "x").citations
    assert (schedule.label, schedule.text) == ("BNSS, Schedules", "Bharatiya Nagarik Suraksha Sanhita, 2023 (Act No. 46 of 2023), Schedules")
    assert section.text == "The Information Technology Act, 2000, s. 66C"
    assert right.text == "The Constitution of India, Article 21"


def test_a_date_that_is_in_the_title_is_not_said_twice(citer, settings):
    registry = document_registry(settings)
    record = registry.get("lci:1")
    registry.upsert(record.model_copy(update={"doc_id": "t2:1", "title": "247th Report (presented 17 April 2023)", "text_path": None}))
    assert citer.cite([item("doc:t2:1:p3", "t2:1", "Text.", status="explanatory")], "x").citations[0].text == "247th Report (presented 17 April 2023)"


def test_what_an_instant_answer_rests_on_is_quoted_too(citer):
    """The repealing section and the notification are not shown as evidence, but they are the proof."""
    repeal = item("act:BNS:s358", "gazette:bns", "(1) The Indian Penal Code is hereby repealed. (2) Notwithstanding the repeal of the Code "
                  "referred to in sub-section (1), it shall not affect the previous operation of the Code so repealed or anything duly done under it, on any day in force.")
    source = "Notification S.O. 850(E), 23 February 2024"
    notice = item("doc:lci:1:p3", "lci:1", PAGES["lci:1"][2], status="notification")
    answer = Answer("status", (Statement("IPC s. 302 is not in force: it was repealed on 1 July 2024 by BNS, section 358.", ("act:BNS:s358",)),
                               Statement("In force since 1 July 2024.", (source, "doc:lci:1:p3"))))
    cited = citer.cite([], "is 302 in force", answer, proofs={"act:BNS:s358": repeal, source: notice})
    first, second = cited.citations
    assert first.label == "BNS s. 358(1)" and first.quote == "(1) The Indian Penal Code is hereby repealed." and first.url.endswith("250883.pdf")
    assert (second.label, second.kind, second.page) == (source, "notification", 3) and second.text.startswith("Law Commission of India, Report No. 279")
    assert [s.citations for s in cited.answer.statements] == [(1,), (2,)]  # the same page under two names is one citation


@pytest.mark.parametrize(("body", "expected"), [
    ("1. Facts.\n2. The fight was sudden and nobody had planned it.\n3. Appeal allowed.", "para 2"),
    ("1. Facts under Section\n2. Law.\n3. As Section 4. The fight was sudden and nobody had planned it.\n4. Appeal allowed.", "para 3"),  # not a new paragraph
    ("1. Facts.\n2. Law. The fight was sudden and nobody had planned it.\n4. Appeal allowed.", "p. 2 of the PDF"),  # the head of 3 is lost: 2 or 3
    ("1. Facts.\n2. The court then said:\n3. The fight was sudden and nobody had planned it.\nSo it held.\n3. We agree.\n4. Allowed.", "p. 2 of the PDF"),  # a quoted 3
    ("1. Facts.\n2. The fight was sudden and nobody had planned it.", "p. 2 of the PDF"),  # nothing shows where 2 ends
    ("1. A.\n2. B.\n3. C.\n4. D. I agree with my brother.\n1. E.\n2. F.\n3. The fight was sudden and nobody had planned it.\n5. G.", "p. 2 of the PDF"),  # another opinion
    ("1. A.\n2. The High Court held:\n3. The fight was sudden and nobody had planned it.\n4. Bail is refused.\nWe agree.\n3. Facts.\n4. Law.\n5. Allowed.", "p. 2 of the PDF"),  # the
    # quoted judgment has paragraphs 3 and 4, and so has this one
    ("1. A.\n2. B.\n3. The fight was sudden and nobody had planned it.\n4. C.\n5. As was held:\n3. A single paragraph of another judgment.\n6. D.", "para 3"),
    ("1. A.\n2. B.\n" + "My learned brother has set out the facts. " * 400 + "The fight was sudden and nobody had planned it.\n3. C.", "p. 2 of the PDF"),  # too far
])
def test_a_paragraph_number_is_only_given_when_it_is_certain(citer, settings, body, expected):
    (settings.paths.normalized_dir / "sc_1.txt").write_bytes(f"Headnote\f{body}".encode())
    quote = "The fight was sudden and nobody had planned it."
    citation, = citer.cite([item("sc:1:p2", "sc:1", quote, passages=(quote,), places=("sc:1:p2",), status="judgment")], "sudden fight").citations
    assert citation.label == f"A. KUMAR v. STATE OF KARNATAKA, [2012] 6 S.C.R. 592, {expected}"


# -- which clause ----------------------------------------------------------------------------------------------------------------------------

ARREST = ("(1) No person who is arrested shall be denied a lawyer. 1. Subs. by the Constitution (First Amendment) Act, 1951, s. 2. (Part III.—Fundamental Rights) "
          "(2) Every person who is arrested shall be produced before a magistrate within twenty-four hours. (3) Nothing in clauses (1) and (2) shall apply to an enemy alien.")
CHEATING = ("(1) Whoever deceives any person is said to cheat. Explanation.—A dishonest concealment of facts is a deception. (2) Whoever cheats shall be punished with "
            "imprisonment for three years. (4) Whoever cheats and thereby dishonestly induces the delivery of property shall be punished with imprisonment for seven years.")


def section(anchor, text, **values):
    return replace(item(anchor, "gazette:bns", text), section=text, **values)


def test_the_text_names_the_clause_not_the_chunk(citer):
    """The PDF prints a page heading before "(2)", so the search found it in the chunk of clause (1)."""
    found = section("act:COI:a22", ARREST, passages=(ARREST,), places=("act:COI:a22(1)",))
    citation, = citer.cite([found], "produced before a magistrate within twenty-four hours").citations
    assert citation.label == "COI art. 22(2)" and citation.quote.startswith("(2) Every person")


def test_what_a_state_changed_is_never_quoted_as_the_law(citer):
    text = ("(1) Any officer may investigate. (2) No proceeding shall be called in question. STATE AMENDMENT Maharashtra Amendment of section 156.—After sub-section (2) add:— "
            "“(3) No Magistrate shall order an investigation against a public servant without sanction.” [Vide Maharashtra Act 33 of 2016, s. 2.]")
    citation, = citer.cite([section("act:CrPC:s156", text)], "investigation against a public servant without sanction").citations
    assert citation.quote in ("(1) Any officer may investigate.", "(2) No proceeding shall be called in question.")
    only = text[text.index("Maharashtra"):]
    citation, = citer.cite([section("act:CrPC:s156", only)], "public servant").citations
    assert (citation.quote, citation.label) == ("", "CrPC s. 156")


def test_an_editors_note_is_not_quoted(citer):
    text = "Cf. the Indian Penal Code (45 of 1860), Explanation 4 to s. 108. Such statements are relevant."
    citation, = citer.cite([section("act:IEA:s32", text)], "Indian Penal Code explanation").citations
    assert citation.quote == "Such statements are relevant."


def test_a_named_clause_is_answered_with_that_clause(citer):
    question = "What does section 318(4) say about a person who cheats by deception?"
    citation, = citer.cite([section("act:BNS:s318", CHEATING, about=("act:BNS:s318(4)",))], question).citations
    assert citation.label == "BNS s. 318(4)" and citation.quote.startswith("(4) Whoever cheats and thereby")


def test_a_named_clause_of_a_clause(citer):
    text = "(1) A person may be arrested— (a) who commits a cognizable offence in the presence of the officer; or (b) against whom a complaint has been made. (2) Others may not."
    citation, = citer.cite([section("act:BNSS:s35", text, about=("act:BNSS:s35(1)(b)",))], "when may the police arrest").citations
    assert citation.label == "BNSS s. 35(1)(b)" and citation.quote == "(b) against whom a complaint has been made."


def test_each_named_clause_has_its_own_citation(citer):
    answer = Answer("exact_lookup", (Statement("A.", ("act:BNS:s318(2)",)), Statement("B.", ("act:BNS:s318(4)",)), Statement("C.", ("act:BNS:s318",))))
    cited = citer.cite([section("act:BNS:s318", CHEATING, about=("act:BNS:s318(2)", "act:BNS:s318(4)")), item("act:BNS:s101", "gazette:bns", LAW)], "x", answer)
    assert [c.label for c in cited.citations] == ["BNS s. 318(2)", "BNS s. 101", "BNS s. 318(4)"]
    assert [s.citations for s in cited.answer.statements] == [(1,), (3,), (1,)] and [e.citation for e in cited.evidence] == [1, 2]


def test_clauses_that_only_the_mapping_table_names_share_one_citation(citer):
    replacement = section("act:BNS:s318", CHEATING, about=("act:BNS:s318(2)", "act:BNS:s318(4)"), relation="successor")
    citation, = citer.cite([replacement], "dishonestly induces the delivery of property").citations
    assert citation.label == "BNS s. 318(4)"


def test_a_clause_that_cannot_be_told_apart_is_not_named(citer):
    citation, = citer.cite([section("act:BNS:s318", CHEATING, about=("act:BNS:s318(3)",))], "whoever cheats shall be punished").citations
    assert citation.label == "BNS s. 318"


def test_a_named_clause_that_was_cut_away_is_not_claimed(citer):
    shown = replace(section("act:BNS:s318", CHEATING, about=("act:BNS:s318(4)",)), text="(1) Whoever deceives any person is said to cheat. …")
    citation, = citer.cite([shown], "cheats").citations
    assert citation.label == "BNS s. 318" and citation.quote in shown.text


def test_the_same_words_in_two_clauses_name_neither(citer):
    text = "(1) Theft is an offence. Whoever does so shall be punished. (2) Robbery is an offence. Whoever does so shall be punished."
    citation, = citer.cite([section("act:BNS:s1", text)], "punished whoever").citations
    assert citation.quote == "Whoever does so shall be punished." and citation.label == "BNS s. 1"


def test_the_reasons_of_a_bill_are_not_the_act(citer):
    reasons = item("act:BNS:sor:pg112", "gazette:bns", "The Bill seeks to replace the Indian Penal Code.", status="explanatory")
    citation, = citer.cite([reasons], "why").citations
    assert citation.kind == "explanatory" and citation.label == "BNS, Statement of Objects and Reasons"
    assert citation.text.endswith("Statement of Objects and Reasons of the Bill: not part of the Act")


def test_the_preamble_is_named(citer):
    preamble = item("act:COI:preamble", "indiacode:coi", "WE, THE PEOPLE OF INDIA, having solemnly resolved", status="consolidated_text")
    assert citer.cite([preamble], "x").citations[0].label == "COI, Preamble"


def test_the_passage_that_was_found_decides_between_equal_sentences(citer):
    text = "Whoever steals shall be punished with a fine. Whoever robs shall be punished with a fine."
    assert citer.cite([section("act:BNS:s1", text, passages=("Whoever robs shall be punished with a fine.",), places=("x",))], "fine").citations[0].quote.startswith("Whoever robs")


def test_a_notification_is_quoted_where_it_appoints_the_day(citer):
    source = "Notification S.O. 850(E), 23 February 2024"
    notice = item("doc:lci:1:p3", "lci:1", "MINISTRY OF HOME AFFAIRS NOTIFICATION New Delhi, the 23rd February, 2024. S.O. 850(E). In exercise of the powers " + "conferred by law " * 20 +
                  "the Central Government "
                  "hereby appoints the 1st day of July, 2024 as the date on which the provisions of the said Sanhita shall come into force.", status="notification")
    answer = Answer("status", (Statement("BNS s. 103 is in force today (23 December 2026).", (source,)),))
    assert citer.cite([], "is BNS 103 in force", answer, proofs={source: notice}).citations[0].quote.startswith("\u2026 hereby appoints the 1st day of July")


def test_a_text_file_that_cannot_be_read_is_said(citer, settings):
    (settings.paths.normalized_dir / "gazette_bns.txt").unlink()
    cited = citer.cite([item("act:BNS:s101", "gazette:bns", LAW)], "murder")
    assert cited.warnings == ("The text of BNS s. 101 could not be read again: its page is not shown.",)


# -- which sentence --------------------------------------------------------------------------------------------------------------------------

MAINTENANCE = ("(1) A Magistrate may order a person to pay an allowance to his wife. (3) If any person so ordered fails to comply, a warrant may be issued for the amount due: "
               "Provided that no warrant shall be issued under this section after one year.")


def test_the_words_of_the_citation_itself_do_not_choose_the_sentence(citer):
    """ "section 125(3)" shares the word "section" with the proviso, which says nothing without its rule."""
    named = section("act:CrPC:s125", MAINTENANCE, about=("act:CrPC:s125(3)",))
    assert citer.cite([named], "What does section 125(3) of the CrPC say?").citations[0].quote.startswith("(3) If any person so ordered")


def test_another_form_of_a_word_counts_as_the_word(citer):
    text = "(1) A person is arrested by touching him. (2) Whoever is declared absconding may be proclaimed."
    assert citer.cite([section("act:BNSS:s1", text)], "declarations of absconders").citations[0].label == "BNSS s. 1(2)"


def test_a_number_printed_inside_a_sentence_begins_a_new_quote(citer):
    """In the Gazette's BNSS s. 480 the lines are out of order: "at the discretion of such officer, o n (6) If a trial ..."."""
    text = ("(1) Bail may be granted. (2) He shall be released on bail, or at the discretion of the officer, o n (6) If a trial is not concluded within sixty days, he shall be "
            "released on bail. (7) Rules may be made.")
    citation, = citer.cite([section("act:BNSS:s480", text)], "bail when a trial is not finished in sixty days").citations
    assert citation.quote.startswith("(6) If a trial") and citation.label == "BNSS s. 480"


def test_a_replacement_is_quoted_where_it_says_the_same(citer):
    old = section("act:CrPC:s125", MAINTENANCE, status="repealed", about=("act:CrPC:s125(3)",))
    new = section("act:BNSS:s144", MAINTENANCE.replace("his wife", "his wife or child"), relation="successor", successor_of="act:CrPC:s125")
    assert [c.label for c in citer.cite([old, new], "CrPC 125(3)").citations] == ["CrPC s. 125(3)", "BNSS s. 144(3)"]


@pytest.mark.parametrize(("pages", "label"), [
    (["Held: The fight was sudden and nobody had planned it.\nCRIMINAL APPELLATE JURISDICTION : Appeal No. 1", "1. Facts.\n2. Law."], "headnote, p. 1 of the PDF"),
    (["Held: The fight was sudden and nobody had planned it.\nCRIMINAL APPELLATE JURISDICTION : Appeal No. 1", "1. Facts.\n2. The fight was sudden and nobody had planned it.\n3. Law."], "para 2"),
])
def test_the_reporters_summary_is_not_the_judgment(citer, settings, pages, label):
    """The headnote is written by the editors of the law report. Words that are in the judgment too are cited from there."""
    (settings.paths.normalized_dir / "sc_1.txt").write_bytes("\f".join(pages).encode())
    quote = "The fight was sudden and nobody had planned it."
    citation, = citer.cite([item("sc:1:pg1", "sc:1", quote, passages=(quote,), places=("sc:1:pg1",), status="judgment")], "sudden fight").citations
    assert citation.label == f"A. KUMAR v. STATE OF KARNATAKA, [2012] 6 S.C.R. 592, {label}" and citation.page == (1 if "headnote" in label else 2)


def test_a_clause_is_quoted_from_its_beginning_when_the_question_has_no_topic(citer):
    text = "(1) Rape is punished. (2) Whoever,— (a) being a police officer, commits rape shall be punished. Explanation.—For the purposes of this sub-section, police means the force."
    found = section("act:BNS:s64", text, about=("act:BNS:s64(2)",), passages=("Explanation.—For the purposes of this sub-section, police means the force.",), places=("x",))
    citation, = citer.cite([found], "What does section 64(2) BNS say?").citations
    assert citation.label == "BNS s. 64(2)" and citation.quote.startswith("(2) Whoever")


def test_a_source_we_have_no_record_of_is_said(citer):
    answer = Answer("status", (Statement("Struck down.", ("sc:unknown",)),))
    assert citer.cite([], "x", answer).warnings == ("No source record for sc:unknown: publisher and link are not shown.",)
