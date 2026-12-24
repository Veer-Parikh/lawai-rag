from __future__ import annotations

import pytest

from bharat_law.ingest.chunking import chunk_record
from bharat_law.ingest.chunking.judgment import body_start, chunk_judgment, clean_pages
from tests.unit.ingest.conftest import make_record

HEAD = ("D\nE\n102 SUPREME COURT REPORTS [2022] 10 S.C.R.\nA\nv.\nB\nMurder – Whether proved – Held: The appeal fails.\n"
        "HELD: 1. The charge is proved. 2. The sentence stands.\n102D")
NUMBERED = [
    HEAD,
    ("CRIMINAL APPELLATE JURISDICTION: Criminal Appeal No. 1 of 2022.\nThe Judgment of the Court was delivered by\n"
     "KRISHNA, J. Leave granted.\n1. This appeal arises from a judgment of the High Court.\n2. The facts are short.\n"
     "2005. That year the deceased left home.\nA B v. C D 103"),
    "3. " + " ".join(f"Sentence number {n} says something about the case." for n in range(20)) + "\n4. The appeal is dismissed.\n"
    "A B v. C D 104",
    "Order accordingly.\nA B v. C D 105",
]


def _chunk(record, settings, count_tokens, pages=NUMBERED):
    return chunk_judgment(record, pages, settings=settings, count_tokens=count_tokens, corpus_version="v1")


def test_margin_letters_and_running_heads_are_dropped():
    text = "\n".join(clean_pages(NUMBERED))
    assert "SUPREME COURT REPORTS" not in text and "\nE\n" not in text and "102D" not in text
    assert "A B v. C D" not in text and "Order accordingly." in text


def test_headnote_children_are_marked(judgment, make_settings, count_tokens):
    chunks = _chunk(judgment, make_settings(), count_tokens).chunks
    headnote = [c for c in chunks if c.kind == "headnote"]
    assert headnote and "HELD: 1. The charge" in " ".join(c.text for c in headnote)
    assert all(c.anchor == "sc:2022_10_1_9:pg1" for c in headnote)
    assert "This appeal arises" not in " ".join(c.text for c in headnote)


def test_headnotes_flag_off_marks_nothing(judgment, make_settings, count_tokens):
    assert {c.kind for c in _chunk(judgment, make_settings(headnotes=False), count_tokens).chunks} == {"body"}


@pytest.mark.parametrize("heading", [
    "CRIMINAL APPELLATE JURISDICTION: Criminal Appeal No. 1", "CIVIL APPELLATE JuRISDICTION : Civil Appeal", "APPELLATE jURISDICTION: Civil Appeal", "Appellate Jurisdiction: Appeal",
    "APPELLA rE JURISDICTION: Civil Appeal", "CIVIL APPELLATl,l JURISDICTION: Civil Appeal", "CRIMINALAPPELLATE c JURISDICTION: Criminal Appeal", "The Judgment of the Court was delivered by", "Judgement of the Court was delivered",
])
def test_the_judgment_begins_at_its_heading(heading):
    assert body_start(["Held: The appeal fails.", heading]) >= len("Held: The appeal fails.\n")


@pytest.mark.parametrize("prose", [
    "forwarded to a Magistrate having such jurisdiction: Provided that no Magistrate shall remand him.", "Scope of revisional jurisdiction: Held: On facts, there was sufficient",
    "Review Jurisdiction: Scope of review in criminal proceedings", "E Jurisdiction: Limited jurisdiction - When there is", "Issue of Overlapping Jurisdiction: 2.1 Maintenance",
    "Writ jurisdiction: Held: The petition lies.", "in exercise of Jurisdiction: under Article 226", "a court of competent Jurisdiction : merely because",
])
def test_running_text_about_jurisdiction_does_not_begin_the_judgment(prose):
    assert body_start(["Held: The appeal fails.", prose]) == 0


@pytest.mark.parametrize("heading", [
    "CIVIL APPELLATE JuR1so1cnoN : Civil Appeal No. 17 of 1951.", "CIVIL APPELLATE JURISDICTION Civil Appeal No. 9676 of 2003.", "ORIGINAL JuRrsDrcnoN : Petition No. 252 of 1956.",
    "CIVILAPPELLATEJURISDICTION; Civil Appeals Nos. 3 and 4 of 2008.", "CRIMINAL APPELLATE JURISDICTION of 1974. Criminal Appeal Nos. 416-18", "CIVIL APPELLATE WRISDICTION: Civil Appeal No. 1 of 1997.",
    "ORIGINAL JUR\\sDiCT\\ON :.Criminal Misc. Petition No. 1740", "CIVIL APPELLATE }UR!SDICTION: Cr. A. No. 190 of 1969",
])
def test_a_heading_the_scan_has_spoilt_begins_the_judgment(heading):
    note = "Held: The appeal fails. [488B]"
    start = body_start([note, f"{heading}\nAppeal by special leave from the judgment of the High Court.\n1. The facts are short."])
    assert len(note) < start <= len(note) + 1 + heading.index("J" if "J" in heading else "}" if "}" in heading else "WR")


@pytest.mark.parametrize("prose", [
    "ASHOK PAL SINGH v. U.P. JUDICIAL SERVICES ASSOCIATION (Civil Appeal No. 13 of 2010)", "NARAYANAN v. ADJUDICATING OFFICER, SEBI (Civil Appeal Nos. 4112-4113 of 2013)",
    "NATIONAL UNIVERSITY OF JURIDICAL SCIENCES (Civil Appeal No. 3085 of 2020)", "Special Leave-Revocation-Jurisdiction of Supreme Court. Appeal No. 4", "Madras Law JourfiDI l/6, referred to. Appeal",
    "HELD : The JUDGMENT under appeal is set aside, Appeal No. 4",
])
def test_other_words_in_capitals_do_not_begin_the_judgment(prose):
    assert body_start([prose, "1. The facts are short. The appellant was convicted by the Sessions Judge."]) == 0


def test_a_clean_heading_counts_before_a_spoilt_one():
    pages = ["Held: The case of 1951 (CIVIL APPELLATE JuR1so1cnoN, Appeal No. 3) is followed.", "CIVIL APPELLATE JURISDICTION: Civil Appeal No. 9.\n1. The facts are short."]
    assert body_start(pages) == len(pages[0]) + 1 + len("CIVIL ")


def test_a_mark_at_the_very_end_belongs_to_the_next_case():
    """The last page of a judgment in the law report often has the first lines of the next one."""
    body = "Held: It fails.\nCML APPELLATE JUR1sorcTioN : Civil Appeal No. 44 of 1950.\n" + "The Court considers the grant. " * 40
    following = "\nCIVIL APPELLATE JURISDICTION : Civil Appeal No. 75 of 1950."
    assert body_start([body + following]) == body.index("JUR1sorcTioN")
    assert body_start(["The Court considers the grant. " * 40 + following]) == 0


def test_a_high_court_judgment_has_no_headnote(make_settings, count_tokens):
    """Only the law report has a summary by its editors. What comes before a heading in a High Court's own copy are the words of the court."""
    record = make_record("hc:7_26:X", tier="t4", authority="judgment", doc_type="judgment", court="High Court of Delhi")
    pages = ["1. The petitioner seeks bail.\n2. The facts are short.", "ORDINARY ORIGINAL JURISDICTION: Rule 3 is quoted.\n3. Bail is granted."]
    chunks = _chunk(record, make_settings({"child_tokens": 10, "overlap_tokens": 0}), count_tokens, pages).chunks
    assert {c.kind for c in chunks} == {"body"}
    assert list(dict.fromkeys(c.anchor for c in chunks)) == [f"hc:7_26:X:p{n}" for n in (1, 2, 3)]


def test_paragraph_anchors_follow_the_numbering(judgment, make_settings, count_tokens):
    chunks = _chunk(judgment, make_settings({"child_tokens": 10, "overlap_tokens": 0}), count_tokens).chunks
    anchors = list(dict.fromkeys(c.anchor for c in chunks if c.kind == "body"))
    assert anchors == ["sc:2022_10_1_9:pg2", *(f"sc:2022_10_1_9:p{n}" for n in (1, 2, 3, 4))]  # "2005." is not a paragraph


def test_unnumbered_judgment_uses_page_anchors(judgment, make_settings, count_tokens):
    pages = ["The appellant was convicted. He appeals.", "We see no error. Appeal dismissed."]
    anchors = {c.anchor for c in _chunk(judgment, make_settings({"child_tokens": 20, "overlap_tokens": 0}), count_tokens,
                                        [p + " Words." * 15 for p in pages]).chunks}
    assert anchors == {"sc:2022_10_1_9:pg1", "sc:2022_10_1_9:pg2"}


def test_windows_respect_the_token_limit_and_overlap(judgment, make_settings, count_tokens):
    result = _chunk(judgment, make_settings({"overlap_tokens": 10}), count_tokens)
    assert all(c.token_count <= 30 for c in result.chunks) and all(p.token_count <= 100 for p in result.parents)
    third = [c for c in result.chunks if c.anchor.endswith(":p3")]
    assert len(third) > 2
    assert third[1].text.split(". ")[0] in third[0].text  # the window starts with the end of the one before


def test_monster_sentence_is_split(judgment, make_settings, count_tokens):
    result = _chunk(judgment, make_settings(), count_tokens, ["word " * 500])
    assert max(c.token_count for c in result.chunks) <= 30
    assert sum(c.text.count("word") for c in result.chunks) >= 500


def test_sentence_window_variant(judgment, make_settings, count_tokens):
    sizes = {"child_tokens": 200, "parent_tokens": 400}
    rolling = _chunk(judgment, make_settings(sizes), count_tokens)
    sentence = _chunk(judgment, make_settings(sizes, judgment="sentence_window"), count_tokens)
    assert len(sentence.chunks) > len(rolling.chunks)
    assert {c.chunker for c in sentence.chunks} == {"judgment-sentence_window-v2"}


def test_baseline_variant(judgment, make_settings, count_tokens):
    result = _chunk(judgment, make_settings(judgment="baseline"), count_tokens)
    assert len(result.parents) == len(result.chunks)  # no hierarchy: a chunk is its own parent
    assert max(c.token_count for c in result.chunks) > 30


def test_payload_has_court_year_and_cited_sections(judgment, make_settings, count_tokens):
    chunk = _chunk(judgment, make_settings(), count_tokens).chunks[0]
    assert chunk.payload["court"] == "Supreme Court of India" and chunk.payload["year"] == 2022
    assert chunk.payload["cited_sections"] == ["act:BNS:s103(1)", "act:BNS:s103", "act:IPC:s302"]
    assert chunk.header == "A versus B › Supreme Court of India › 2022"
    assert "effective_from" not in chunk.payload


def test_report_uses_page_anchors(make_settings, count_tokens):
    record = make_record("lci:report-262", tier="t2", authority="explanatory", doc_type="report", title="Report 262",
                         publisher="Law Commission of India")
    result = chunk_record(record, ["The death penalty. " * 20, "We recommend abolition."], settings=make_settings(),
                          count_tokens=count_tokens, corpus_version="v1")
    assert result.chunks[0].anchor == "doc:lci:report-262:p1" and result.chunks[0].payload["authority"] == "explanatory"
    assert result.chunks[0].header == "Report 262 › Law Commission of India"


def test_dispatch_by_document_type(bns, judgment, make_settings, count_tokens):
    kwargs = {"settings": make_settings(), "count_tokens": count_tokens, "corpus_version": "v1"}
    assert chunk_record(judgment, NUMBERED, **kwargs).chunks[0].chunker == "judgment-rolling-v2"
    notification = make_record("gazette:so-850e-bns-commencement", authority="gazette", doc_type="notification")
    assert chunk_record(notification, ["S.O. 850(E). The date is 1 July 2024."], **kwargs).chunks[0].anchor == \
        "doc:gazette:so-850e-bns-commencement:p1"


def test_text_run_into_a_running_head_is_kept():
    line = "372 SUPREME COURT REPORTS [1964] the appellant contended that the notice was bad because it did not state the grounds"
    assert clean_pages([line]) == [line]


@pytest.mark.parametrize("opening", [
    "The following Judgments were delivered. KANIA C. J.",
    "The Judgment of SHELAT, Acting C.J. and DUA, J. was delivered by DUA, J.",
    "The following Order of the Court was delivered :",
    "The Judgment of the Cou~t was delivered by RAJU, J.",
])
def test_other_ways_to_say_that_the_judgment_was_delivered(opening):
    headnote = "Held, that the appeal must fail. "
    text = f"{headnote * 4}{opening} This appeal is by special leave. {'The facts are these. ' * 40}"
    assert text[: body_start([text])].strip().startswith(headnote.strip())
    assert body_start([text]) >= len(headnote * 4) - 1


def test_a_judgment_that_was_delivered_elsewhere_is_no_mark():
    late = f"{'The facts are these. ' * 40}The order of the High Court was delivered by a single Judge. {'We agree. ' * 5}"
    assert body_start([late]) == 0
    assert body_start([f"The Sessions Court delivered judgment on May 4. {'The facts are these. ' * 40}"]) == 0
