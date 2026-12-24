import assert from "node:assert/strict";
import { test } from "node:test";
import type { Judgment, JudgmentPassage } from "../api.ts";
import { citedByAct, citeCase, findPlace, judgmentHref, layoutPassage, missingPlace, partiesOf, pointAt, wordsFor } from "./judgment.ts";

const passage = (anchor: string, text: string, more: Partial<JudgmentPassage> = {}): JudgmentPassage => ({
  anchor, text, paragraph: /^p\d/.test(anchor) ? Number(anchor.slice(1)) : null, page: 1, headnote: false, ...more,
});
const lines = (text: string) => layoutPassage(text).map(({ start, end }) => text.slice(start, end).replace(/\s+/g, " ").trim());

test("a source opens the judgment at its own paragraph", () => {
  assert.equal(judgmentHref("sc:2024_1_114_139:p26"), "/judgment/sc:2024_1_114_139#p26");
  assert.equal(judgmentHref("hc:7_26:DLHC010863282025_1_2025-11-06:pg1"), "/judgment/hc:7_26:DLHC010863282025_1_2025-11-06#pg1");
  assert.equal(judgmentHref("sc:2024_1_114_139"), "/judgment/sc:2024_1_114_139");
  for (const other of ["act:IPC:s302", "doc:lci:report-1:p3", "", null, undefined]) assert.equal(judgmentHref(other), null);
});

test("the paragraph with the quoted words is the one that is meant, not the one where the passage begins", () => {
  const passages = [
    passage("pg1", "Held: the appeal fails.", { headnote: true }), passage("pg1", "Leave granted."), passage("p1", "1. The facts are short."),
    passage("p2", "2. The accused was not\nheard."), passage("p3", "3. The appeal fails."),
  ];
  assert.equal(findPlace(passages, "p1", "The accused was not heard."), 3);
  assert.equal(findPlace(passages, "p1", ""), 2);
  assert.equal(findPlace(passages, "p1", "words that are not there"), 2);
  assert.equal(findPlace(passages, "pg1", "the appeal fails"), 0);
  assert.equal(findPlace(passages, "pg1", ""), 1, "the court's own words before the summary of the editors");
  assert.equal(findPlace(passages, "p9", ""), -1);
  assert.equal(findPlace(passages, "pg4", "The accused was not heard."), 3, "a few places go by another name in the index: then the words lead there");
  assert.equal(findPlace(passages, "", ""), -1);
});

test("the quoted words belong to the place that the source led to, and to no other", () => {
  pointAt("sc:2024_1_114_139:p12", "was not heard");
  assert.equal(wordsFor("sc:2024_1_114_139", "p12"), "was not heard");
  assert.equal(wordsFor("sc:2024_1_114_139", "p5"), "", "a paragraph that the reader went to");
  assert.equal(wordsFor("sc:2011_8_83_104", "p12"), "", "another judgment");
  pointAt("act:IPC:s302", "Whoever commits murder");
  assert.equal(wordsFor("sc:2024_1_114_139", "p12"), "");
});

test("a link to a place that the text does not have says which one it meant", () => {
  const passages = [passage("pg1", "Leave granted."), passage("p2", "2. The appeal fails.")];
  assert.equal(missingPlace(passages, "p99"), "paragraph 99");
  assert.equal(missingPlace(passages, "pg7"), "page 7");
  for (const fine of ["", "p2", "pg1", "text-title"]) assert.equal(missingPlace(passages, fine), "", fine);
  assert.equal(missingPlace(passages, "pg7", "The appeal fails"), "", "it was found by its words");
});

test("lines of the PDF become paragraphs, and no word is changed or lost", () => {
  const text = [
    "2. The appellant had extended a financial debt of around fifty million",
    "dollars to the corporate debtor.",
    "The resolution plan was approved by the committee of creditors in",
    "2019, and it provided that (a) the debt be paid under Section 30(2)",
    "(b) of the Code, and that:",
    "(i) nothing else be due; and",
    "(ii) the creditor be informed.",
  ].join("\n");
  assert.deepEqual(lines(text), [
    "2. The appellant had extended a financial debt of around fifty million dollars to the corporate debtor.",
    "The resolution plan was approved by the committee of creditors in 2019, and it provided that (a) the debt be paid under Section 30(2) (b) of the Code, and that:",
    "(i) nothing else be due; and",
    "(ii) the creditor be informed.",
  ]);
  assert.equal(layoutPassage(text).map(({ start, end }) => text.slice(start, end)).join(""), text);
});

test("the head of a judgment keeps its lines, and a footnote number does not break a sentence", () => {
  assert.deepEqual(lines("* IN THE HIGH COURT OF DELHI AT NEW DELHI\n+ CRL.M.C. 7811/2025, CRL.M.A. 32720/2025 & CRL.M.A.\n32721/2025\nCORAM:\nHON'BLE MR. JUSTICE AJAY DIGPAUL\nJUDGMENT"), [
    "* IN THE HIGH COURT OF DELHI AT NEW DELHI", "+ CRL.M.C. 7811/2025, CRL.M.A. 32720/2025 & CRL.M.A. 32721/2025", "CORAM:", "HON'BLE MR. JUSTICE AJAY DIGPAUL", "JUDGMENT",
  ]);
  assert.deepEqual(lines("Whether Section 30(2)(b)(ii) of the Insolvency and Bankruptcy Code,\n20161\n, as amended in 2019, entitles the dissenting financial creditor"), [
    "Whether Section 30(2)(b)(ii) of the Insolvency and Bankruptcy Code, 20161 , as amended in 2019, entitles the dissenting financial creditor",
  ]);
  assert.deepEqual(lines("The very same grounds have already been urged before the MM and then again before the learned\nASJ."), [
    "The very same grounds have already been urged before the MM and then again before the learned ASJ.",
  ], "a short name in capitals is no heading");
  assert.deepEqual(layoutPassage(""), []);
});

const CASE = {
  title: "SK. YUSUF versus STATE OF WEST BENGAL", court: "Supreme Court of India", citation: "[2011] 8 S.C.R. 83", case_id: "2011 INSC 415", decided_on: "2011-06-14",
} as Judgment;

test("a judgment is cited like in the results, with the paragraph that is copied", () => {
  assert.equal(citeCase(CASE), "Sk. Yusuf v. State of West Bengal, [2011] 8 S.C.R. 83, 2011 INSC 415 (Supreme Court of India, 14 June 2011)");
  assert.equal(citeCase(CASE, passage("p26", "")), "Sk. Yusuf v. State of West Bengal, [2011] 8 S.C.R. 83, 2011 INSC 415 (Supreme Court of India, 14 June 2011), para 26");
  assert.equal(citeCase(CASE, passage("pg3", "", { page: 3 })), "Sk. Yusuf v. State of West Bengal, [2011] 8 S.C.R. 83, 2011 INSC 415 (Supreme Court of India, 14 June 2011), p. 3 of the PDF");
  assert.equal(citeCase(CASE, passage("pg3", "", { page: 3, headnote: true })), "Sk. Yusuf v. State of West Bengal, [2011] 8 S.C.R. 83, 2011 INSC 415 (Supreme Court of India, 14 June 2011), headnote, p. 3 of the PDF");
  assert.equal(citeCase({ ...CASE, title: "CRL.M.C./7811/2025 of A Vs B", citation: null, case_id: "CRL.M.C./7811/2025", court: "High Court of Delhi", decided_on: null }), "A v. B, CRL.M.C./7811/2025 (High Court of Delhi)");
});

test("the parties stand on lines of their own", () => {
  assert.deepEqual(partiesOf("SK. YUSUF versus STATE OF WEST BENGAL"), ["Sk. Yusuf", "State of West Bengal"]);
  assert.deepEqual(partiesOf("IN RE: BERUBARI UNION"), ["In Re: Berubari Union"]);
});

test("the sections that a judgment cites are grouped by Act, in the order of their numbers, each once", () => {
  const found = citedByAct(["act:IPC:s304", "act:IPC:s34", "act:IPC:s304(1)", "act:COI:a21", "act:CrPC:s482", "act:IPC:s304B", "something else"]);
  assert.deepEqual(found.map(({ title, sections }) => [title, sections.map(({ number }) => number)]), [
    ["Indian Penal Code, 1860", ["34", "304", "304B"]], ["Code of Criminal Procedure, 1973", ["482"]], ["Constitution of India", ["21"]],
  ]);
  assert.deepEqual(found[0].sections[0].ref, { code: "IPC", section: "34" });
  assert.equal(found[2].sections[0].ref, null);
});
