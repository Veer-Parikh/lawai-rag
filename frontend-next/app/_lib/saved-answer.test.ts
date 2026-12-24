import assert from "node:assert/strict";
import { test } from "node:test";
import type { Citation, Evidence, SearchResponse } from "../api.ts";
import { toSavedAnswer } from "./saved-answer.ts";
import { isWithdrawn, statusLabel, statusOn, verdict } from "./status.ts";

const evidence = (extra: Partial<Evidence> = {}): Evidence => ({
  anchor: "act:IPC:s302", title: "Indian Penal Code, 1860 (IPC) › Section 302. Punishment for murder", text: "Whoever commits murder…",
  doc_id: "indiacode:IPC", authority: "india_code", status: "repealed", score: null, tokens: 24, matched: [], notes: [], relation: null,
  successor_of: null, wording_known: true, court_note: false, also_in: [], cited_by: 0, trimmed: false, citation: 1, ...extra,
});
const citation = (extra: Partial<Citation> = {}): Citation => ({
  number: 1, kind: "statute", label: "IPC s. 302", text: "Indian Penal Code, 1860, s. 302", anchor: "act:IPC:s302", quote: "Whoever commits murder",
  page: 74, source: "India Code", url: "https://indiacode.gov.in/x", file: null, issued_on: null, retrieved_on: null, licence: "", ...extra,
});
const result = (extra: Partial<SearchResponse> = {}): SearchResponse => ({
  route: "search",
  plan: { intent: "conceptual", decided_by: "rules", text: "", provisions: [], acts: [], court: null, cases: [], domain: null, as_of: null, filters: {}, steps: [] },
  answer: null, gate: { tier: "HIGH", reasons: [], top_score: 0.9 }, evidence: [evidence()], citations: [citation()], candidates: [], lists: null,
  reranked: true, warnings: [], timings_ms: {}, cache: null, guardrails: { masked: [], injection: null, personal: false }, config_hash: "", corpus_version: "", ...extra,
});

test("low evidence is an abstention, on screen and in the memo", () => {
  const low = result({ gate: { tier: "LOW", reasons: ["Nothing found is relevant enough."], top_score: 0 } });
  assert.equal(verdict(low).state, "abstained");
  const saved = toSavedAnswer(low);
  assert.equal(saved.answer, "Nothing found is relevant enough.");
  assert.deepEqual(saved.citations, []);
});

test("what the records say stands, even where nothing was there to search", () => {
  const day = "BNS s. 103 was not in force before";
  const told = result({
    route: "fast", evidence: [], gate: { tier: "LOW", reasons: [`${day} 2024-07-01.`], top_score: null },
    answer: { kind: "exact_lookup", statements: [{ text: `${day} 1 July 2024.`, sources: [], citations: [1] }], diff: [] },
    citations: [citation({ kind: "notification", text: "S.O. 850(E), Ministry of Home Affairs", url: "https://egazette.gov.in/x.pdf" })],
  });
  assert.equal(verdict(told).state, "supported");
  const saved = toSavedAnswer(told);
  assert.equal(saved.answer, `${day} 1 July 2024. [1]`);
  assert.equal(saved.confidence_tier, "HIGH");
  assert.deepEqual(saved.citation_warnings, []);
  assert.deepEqual(saved.citations.map(({ text }) => text), ["[1] S.O. 850(E), Ministry of Home Affairs"]);
  assert.deepEqual(saved.sources.map(({ source_file: name, source_url: url }) => [name, url]), [["S.O. 850(E), Ministry of Home Affairs", "https://egazette.gov.in/x.pdf"]]); // without a source the memo says "not answered"
  const doubted = { ...told, gate: { ...told.gate, reasons: [...told.gate.reasons, "The mapping has not been verified."] } };
  assert.equal(verdict(doubted).state, "incomplete");
  assert.equal(toSavedAnswer(doubted).confidence_tier, "MEDIUM");
});

test("nothing found is never shown as supported", () => {
  assert.equal(verdict(result({ evidence: [], citations: [] })).state, "abstained");
  assert.equal(verdict(result({ route: "clarify" })).state, "clarify");
  assert.equal(verdict(result({ route: "refuse" })).state, "refused");
});

test("points to check travel into the memo", () => {
  const saved = toSavedAnswer(result({ gate: { tier: "MEDIUM", reasons: ["The mapping has not been verified."], top_score: null }, warnings: ["General information."] }));
  assert.deepEqual(saved.citation_warnings, ["The mapping has not been verified.", "General information."]);
});

test("an answer from the records keeps its numbers, a search says that nothing was written", () => {
  const fast = toSavedAnswer(result({ route: "fast", answer: { kind: "compare", statements: [{ text: "Repealed.", sources: [], citations: [1, 3] }], diff: [{ op: "removed", text: "two" }, { op: "added", text: "ten" }] } }));
  assert.match(fast.answer, /^Repealed\. \[1\] \[3\]/);
  assert.match(fast.answer, /~~two~~ \*\*ten\*\*/);
  assert.match(toSavedAnswer(result()).answer, /No answer was written/);
});

test("the memo finds the Act, the section and the link of each source", () => {
  const [source] = toSavedAnswer(result()).sources;
  assert.equal(source.act_name, "Indian Penal Code, 1860 (IPC)");
  assert.equal(source.section, "302. Punishment for murder");
  assert.equal(source.source_url, "https://indiacode.gov.in/x");
  const [judgment] = toSavedAnswer(result({ evidence: [evidence({ anchor: "sc:1:p1", title: "A versus B", status: "judgment" })] })).sources;
  assert.equal(judgment.case_name, "A versus B");
  assert.equal(judgment.act_name, null);
});

test("a whole schedule does not outgrow what the service accepts", () => {
  const saved = toSavedAnswer(result({ evidence: [evidence({ text: "x".repeat(194_374) })] }));
  assert.ok(JSON.stringify(saved).length < 20_000);
  assert.equal(saved.found?.evidence[0].trimmed, true);
  assert.deepEqual(saved.found?.evidence[0].notes, ["Only the beginning of this text was kept with the result."]);
});

test("an unknown status keeps its own name and does not look like a known one", () => {
  assert.deepEqual(statusLabel("on_hold"), { label: "On hold", sign: "asking" });
  assert.equal(statusLabel(null).label, "Status not known");
  assert.equal(isWithdrawn("repealed"), true);
  assert.equal(isWithdrawn("undated"), false);
});

test("a status on another day names the day, and is never read as the day of the repeal", () => {
  assert.equal(statusOn("in_force", "2024-06-01"), "On 1 June 2024: in force");
  assert.equal(statusOn("repealed", "2025-01-01"), "On 1 January 2025: repealed");
  assert.equal(statusOn("repealed", null), "Repealed");
  assert.equal(statusOn("consolidated_text", "2020-01-01"), "Consolidated text, no dated versions");
});

test("a result of a limited search says so for good, in the memo and when it is asked again", () => {
  const asked = { scope: "judgments", narrow: { court: "delhi", from: 2023 } } as const;
  const low = result({ gate: { tier: "LOW", reasons: ["Nothing found is relevant enough."], top_score: 0 } });
  const saved = toSavedAnswer(low, asked);
  assert.equal(saved.answer, "Limited search: only judgments, Delhi High Court, from 2023.\n\nNothing found is relevant enough.");
  assert.deepEqual(saved.found?.asked, asked);
  assert.deepEqual(saved.citation_warnings, []); // the memo reads a warning as "partly supported"
  assert.equal(toSavedAnswer(low).answer, "Nothing found is relevant enough.");
  assert.equal(toSavedAnswer(low).found?.asked, undefined);
});
