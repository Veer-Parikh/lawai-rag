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
    assert first.label == "BNS s. 358" and first.quote == "(1) The Indian Penal Code is hereby repealed." and first.url.endswith("250883.pdf")
    assert (second.label, second.kind, second.page) == (source, "notification", 3) and second.text.startswith("Law Commission of India, Report No. 279")
    assert [s.citations for s in cited.answer.statements] == [(1,), (2,)]  # the same page under two names is one citation


@pytest.mark.parametrize(("body", "expected"), [
    ("1. Facts.\n2. The fight was sudden and nobody had planned it.\n3. Appeal allowed.", "para 2"),
    ("1. Facts under Section\n2. Law.\n3. As Section 4. The fight was sudden and nobody had planned it.\n4. Appeal allowed.", "para 3"),  # not a new paragraph
    ("1. Facts.\n2. Law. The fight was sudden and nobody had planned it.\n4. Appeal allowed.", "p. 2 of the PDF"),  # the head of 3 is lost: 2 or 3
    ("1. Facts.\n2. The court then said:\n3. The fight was sudden and nobody had planned it.\nSo it held.\n3. We agree.\n4. Allowed.", "p. 2 of the PDF"),  # a quoted 3
    ("1. Facts.\n2. The fight was sudden and nobody had planned it.", "p. 2 of the PDF"),  # nothing shows where 2 ends
    ("1. A.\n2. B.\n3. C.\n4. D. I agree with my brother.\n1. E.\n2. F.\n3. The fight was sudden and nobody had planned it.\n5. G.", "p. 2 of the PDF"),  # another opinion
    ("1. A.\n2. B.\n" + "My learned brother has set out the facts. " * 400 + "The fight was sudden and nobody had planned it.\n3. C.", "p. 2 of the PDF"),  # too far
])
def test_a_paragraph_number_is_only_given_when_it_is_certain(citer, settings, body, expected):
    (settings.paths.normalized_dir / "sc_1.txt").write_bytes(f"Headnote\f{body}".encode())
    quote = "The fight was sudden and nobody had planned it."
    citation, = citer.cite([item("sc:1:p2", "sc:1", quote, passages=(quote,), places=("sc:1:p2",), status="judgment")], "sudden fight").citations
    assert citation.label == f"A. KUMAR v. STATE OF KARNATAKA, [2012] 6 S.C.R. 592, {expected}"
