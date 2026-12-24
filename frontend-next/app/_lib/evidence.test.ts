import assert from "node:assert/strict";
import { test } from "node:test";
import type { Citation, Evidence } from "../api.ts";
import { authorities, caseName, readable, sectionOf, sourceLink, sourceName } from "./evidence.ts";
import { plateOf } from "./plate.ts";

const citation = (number: number, extra: Partial<Citation>): Citation => ({
  number, kind: "statute", label: "", text: "", anchor: null, quote: "", page: null, source: "", url: null, file: null, issued_on: null, retrieved_on: null, licence: "", ...extra,
});
const item = (anchor: string, title: string, extra: Partial<Evidence> = {}): Evidence => ({
  anchor, title, text: "", doc_id: "", authority: "", status: "in_force", score: null, tokens: 0, matched: [], notes: [], relation: null,
  successor_of: null, wording_known: true, court_note: false, also_in: [], cited_by: 0, trimmed: false, citation: null, ...extra,
});

test("a written answer sets the sources that it names apart from the others", () => {
  const found = { citations: [citation(1, {}), citation(2, {}), citation(3, {})], evidence: [] };
  const used = (extra: object) => authorities({ ...found, ...extra } as never).filter((authority) => authority.used).map(({ number }) => number);
  const written = { state: "answered", cited: [3], text: "", flags: [], notices: [], disclaimer: "", model: "" };
  assert.deepEqual(used({}), [1, 2, 3]);
  assert.deepEqual(used({ written }), [3]);
  assert.deepEqual(used({ written, answer: { kind: "", statements: [{ text: "", sources: [], citations: [1] }], diff: [] } }), [1, 3]);
  assert.deepEqual(used({ written: { ...written, state: "withheld", cited: [] } }), [1, 2, 3]);
});

test("names of cases are written in ordinary letters", () => {
  for (const [printed, name] of [
    ["GOLAM HUSSAIN ALIAS GAMA versus THE COMMISSIONER OF POLICE, CALCUTTA, AND OTHERS", "Golam Hussain alias Gama v. The Commissioner of Police, Calcutta, and Others"],
    ["SK. YUSUF versus STATE OF WEST BENGAL", "Sk. Yusuf v. State of West Bengal"],
    ["GULFISHA FATIMA versus STATE (GOVT. OF NCT OF DELHI)", "Gulfisha Fatima v. State (Govt. of NCT of Delhi)"],
    ["GURU DEV SINGH versus STATE OF M.P.", "Guru Dev Singh v. State of M.P."],
    ["AMBALAL SARABHAI ENTERPRISE LIMITED versus KS INFRASPACE LLP LIMITED AND ANOTHER", "Ambalal Sarabhai Enterprise Limited v. KS Infraspace LLP Limited and Another"],
    ["IN RE: RIGHT TO PRIVACY OF ADOLESCENTS versus", "In Re: Right to Privacy of Adolescents"],
    ["BHANWAR SINGH & ORS. versus CBI", "Bhanwar Singh & Ors. v. CBI"],
    ["SMT. MARY D'SOUZA versus B.S.N.L. LTD.", "Smt. Mary D'Souza v. B.S.N.L. Ltd."],
    ["Joseph Shine v. Union of India", "Joseph Shine v. Union of India"],
    // The Delhi High Court: the number of the case comes first, and some judgments have no title at all.
    ["CRL.M.C./7811/2025 of SHARMA WELDING STORE & ORS. Vs FORTUNE WELD", "Sharma Welding Store & Ors. v. Fortune Weld"],
    ["W.P.(CRL)/213/2024 of MR. ROHIT SHARMA Vs THE STATE NCT OF DELHI  & ANR.", "Mr. Rohit Sharma v. The State NCT of Delhi & Anr."],
    ["BAIL APPLN./184/2024 of NEERAJ KUAMR ALIAS RAHUL Vs STATE GNCT OF DELHI", "Neeraj Kuamr alias Rahul v. State GNCT of Delhi"],
    ["DLHC010000312025_1_2025-08-19", "Case without a title, DLHC010000312025"],
  ]) assert.equal(caseName(printed), name);
});

test("a judgment of the High Court has its number once, and is not taken for one of the Supreme Court", () => {
  const cited = citation(1, {
    kind: "judgment", source: "High Court of Delhi (via the AWS Open Data registry)", issued_on: "2025-11-06",
    label: "SHARMA WELDING STORE & ORS. v. FORTUNE WELD, CRL.M.C./7811/2025, High Court of Delhi, para 18",
    text: "SHARMA WELDING STORE & ORS. v. FORTUNE WELD, CRL.M.C./7811/2025 (High Court of Delhi, 6 November 2025), para 18",
  });
  const passage = item("hc:7_26:DLHC010863282025_1_2025-11-06:p18", "CRL.M.C./7811/2025 of SHARMA WELDING STORE & ORS. Vs FORTUNE WELD", { status: "judgment", citation: 1 });
  const [shown] = authorities({ citations: [cited], evidence: [passage] });
  assert.equal(shown.title, "Sharma Welding Store & Ors. v. Fortune Weld");
  assert.equal(shown.from, "High Court of Delhi, 6 November 2025");
  assert.equal(shown.reference, "CRL.M.C./7811/2025 (High Court of Delhi, 6 November 2025), para 18");
  assert.equal(plateOf(shown).small, "High Ct");
  const [named] = authorities({ citations: [cited], evidence: [] });
  assert.equal(named.title, "Sharma Welding Store & Ors. v. Fortune Weld");
  assert.equal(plateOf(named).small, "High Ct");
});

test("anchors name a section only for the six codes", () => {
  assert.deepEqual(sectionOf("act:IPC:s302"), { code: "IPC", section: "302" });
  assert.deepEqual(sectionOf("act:BNS:s131:expl1"), { code: "BNS", section: "131" });
  assert.deepEqual(sectionOf("act:CrPC:s41A"), { code: "CrPC", section: "41A" });
  for (const anchor of ["act:pocso-act-2012:s6", "sc:2011_8_83_104:p26", "", null]) assert.equal(sectionOf(anchor), null);
});

test("dates in notes are written out", () => {
  assert.equal(readable("Repealed on 2024-07-01 by BNS, section 358."), "Repealed on 1 July 2024 by BNS, section 358.");
});

test("authorities follow their numbers, with and without a passage", () => {
  const list = authorities(
    {
      citations: [
        citation(3, { label: "BNS s. 358(1)", text: "Bharatiya Nyaya Sanhita, 2023 (Act No. 45 of 2023), s. 358(1)", anchor: "act:BNS:s358", quote: "(1) The Indian Penal Code is hereby repealed." }),
        citation(1, { label: "IPC s. 302", text: "Indian Penal Code, 1860 (Act No. 45 of 1860), s. 302" }),
        citation(2, { kind: "judgment", source: "Supreme Court of India (via the AWS Open Data registry)", issued_on: "2011-06-14", label: "SK. YUSUF v. STATE OF WEST BENGAL, [2011] 8 S.C.R. 83, para 26", text: "SK. YUSUF v. STATE OF WEST BENGAL, [2011] 8 S.C.R. 83, 2011 INSC 415 (Supreme Court of India, 14 June 2011), para 26" }),
      ],
      evidence: [
        item("sc:2011_8_83_104:p26", "SK. YUSUF versus STATE OF WEST BENGAL", { status: "judgment", citation: 2 }),
        item("act:IPC:s302", "Indian Penal Code, 1860 (IPC) › Section 302. Punishment for murder", { citation: 1, status: "repealed" }),
        item("act:pocso-act-2012:s6", "The Protection of Children from Sexual Offences Act, 2012 › Section 6. Punishment for aggravated penetrative sexual assault"),
        item("act:BNS:s103", "Bharatiya Nyaya Sanhita, 2023 (BNS) › Section 103"),
      ],
    },
    () => "Heading from the crosswalk",
  );
  assert.deepEqual(list.map(({ number, kind, from, section, title }) => [number, kind, from, section, title]), [
    [1, "statute", "Indian Penal Code, 1860", "302", "Punishment for murder"],
    [2, "judgment", "Supreme Court of India, 14 June 2011", "", "Sk. Yusuf v. State of West Bengal"],
    [3, "reference", "", "", "BNS s. 358(1)"],
    [null, "statute", "Protection of Children from Sexual Offences Act, 2012", "6", "Punishment for aggravated penetrative sexual assault"],
    [null, "statute", "Bharatiya Nyaya Sanhita, 2023", "103", "Heading from the crosswalk"],
  ]);
  assert.deepEqual(list.map(({ label }) => label), [
    "IPC s. 302", "Sk. Yusuf v. State of West Bengal", "BNS s. 358(1)", "Protection of Children from Sexual Offences Act, 2012, s. 6", "BNS s. 103",
  ]);
  assert.equal(list[1].reference, "[2011] 8 S.C.R. 83, 2011 INSC 415 (Supreme Court of India, 14 June 2011), para 26");
  assert.deepEqual(list[2].ref, { code: "BNS", section: "358" });
});

test("an article of the Constitution has its number and its heading", () => {
  const [article] = authorities({
    citations: [citation(1, { label: "COI art. 21", text: "The Constitution of India, Article 21", anchor: "act:COI:a21" })],
    evidence: [item("act:COI:a21", "The Constitution of India › Article 21. Protection of life and personal liberty", { citation: 1, status: "consolidated_text" })],
  });
  assert.deepEqual([article.section, article.title, article.label], ["21", "Protection of life and personal liberty", "Constitution of India, art. 21"]);
  assert.deepEqual([plateOf(article).big, plateOf(article).small], ["21", "Const."]);
  const [unnumbered] = authorities({ citations: [], evidence: [item("act:ni-act-1881:sch:pg2", "The Negotiable Instruments Act, 1881 › Schedules")] });
  assert.equal(unnumbered.label, "Negotiable Instruments Act, 1881, Schedules");
});

test("a source without a passage of its own has the status of the section that was shown", () => {
  const found = {
    citations: [citation(1, { label: "IPC s. 376(1)", anchor: "act:IPC:s376" }), citation(4, { label: "IPC s. 376(2)", anchor: "act:IPC:s376" }), citation(5, { label: "BNS s. 358(1)", anchor: "act:BNS:s358" })],
    evidence: [item("act:IPC:s376", "Indian Penal Code, 1860 (IPC) › Section 376. Punishment for rape", { citation: 1, status: "repealed" })],
  };
  const list = authorities(found);
  assert.deepEqual(list.map(({ status }) => status), ["repealed", "repealed", null]);
  assert.deepEqual(list.map((authority) => plateOf(authority).withdrawn), [true, true, false]);
});

test("a link opens a PDF at the page, and an archive as it is", () => {
  assert.equal(sourceLink({ url: "https://egazette.gov.in/a/250883.pdf", page: 34 }), "https://egazette.gov.in/a/250883.pdf#page=34");
  assert.equal(sourceLink({ url: "https://example.org/english.tar", page: 8 }), "https://example.org/english.tar");
  assert.equal(sourceLink({ url: null, page: 8 }), null);
});

test("sources go by the name that readers know", () => {
  assert.equal(sourceName("Controller of Publications, Government of India (The Gazette of India)"), "Gazette of India");
  assert.equal(sourceName("Legislative Department, Ministry of Law and Justice (India Code)"), "India Code");
  assert.equal(sourceName("Supreme Court of India (via the AWS Open Data registry)"), "Supreme Court of India");
  assert.equal(sourceName("Law Commission of India"), "Law Commission of India");
});
