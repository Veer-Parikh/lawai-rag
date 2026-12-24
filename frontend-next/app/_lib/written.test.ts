import assert from "node:assert/strict";
import { test } from "node:test";
import type { ChatAnswer, ChatFound, Evidence, SearchResponse } from "../api.ts";
import { toSavedAnswer } from "./saved-answer.ts";
import { verdict } from "./status.ts";
import { foundOf, noticesOf, pointsOf } from "./written.ts";

const evidence = [1, 2].map((citation) => ({ anchor: `act:BNS:s${citation}`, title: `Bharatiya Nyaya Sanhita, 2023 (BNS) › Section ${citation}. Heading`, text: "Text", status: "in_force", citation })) as Evidence[];
const citations = [1, 2].map((number) => ({ number, kind: "statute", label: `BNS s. ${number}`, text: `Bharatiya Nyaya Sanhita, 2023, s. ${number}`, quote: `Words of ${number}`, url: null })) as unknown as SearchResponse["citations"];
const result = (extra: Partial<ChatFound> = {}) => ({
  route: "search", answer: null, gate: { tier: "HIGH", reasons: [], top_score: 0.9 }, evidence, citations, warnings: [], model: "model-1", prompt_version: "v1", ...extra,
}) as ChatFound;
const written = (extra: Partial<ChatAnswer> = {}): ChatAnswer => ({
  state: "answered", source: "llm", text: "Murder is punished with death [1].\n- So it is.", tier: "HIGH", cited: [1], flags: [], notices: [], disclaimer: "General information.", age_s: null, timings_ms: {}, ...extra,
});
/** As it is kept with a result. */
const kept = (notices: string[]) => ({ ...written({ notices }), model: "model-1" });
const flag = (message: string, severe = false) => ({ kind: "x", message, severe });
const RECORDS = { kind: "exact_lookup", statements: [{ text: "It was repealed.", sources: [], citations: [1] }], diff: [] };

test("only what was written from the sources is added to a result", () => {
  const found = result();
  assert.equal(foundOf(found, null), found);
  assert.equal(foundOf(found, written({ source: "records" })), found);
  assert.equal(foundOf(result({ gate: { tier: "LOW", reasons: [], top_score: null } }), written({ source: "none", state: "abstained" })).written, undefined);
  assert.equal(foundOf(result({ route: "refuse" }), written({ source: "none", state: "refused" })).written, undefined);
  assert.deepEqual(foundOf(found, written({ source: "cache" })).written, {
    state: "answered", text: "Murder is punished with death [1].\n- So it is.", cited: [1], flags: [], notices: [], disclaimer: "General information.", model: "model-1",
  });
});

test("an answer is as good as its evidence and its check, and says what is wrong with it", () => {
  assert.deepEqual([verdict(foundOf(result(), written())).state, pointsOf(foundOf(result(), written()))], ["supported", []]);
  const doubtful = foundOf(result({ gate: { tier: "HIGH", reasons: [], top_score: 1 } }), written({ flags: [flag("One paragraph names no source.")] }));
  assert.equal(verdict(doubtful).state, "incomplete");
  assert.deepEqual(pointsOf(doubtful), ["One paragraph names no source."]);
  const medium = foundOf(result({ gate: { tier: "MEDIUM", reasons: ["Not the law itself."], top_score: 1 } }), written({ flags: [flag("One paragraph names no source.")] }));
  assert.deepEqual(pointsOf(medium), ["Not the law itself.", "One paragraph names no source."]);
});

test("what the sources do not answer is no answer, however well they match", () => {
  const found = foundOf(result(), written({ state: "abstained", text: "The sources that were found do not answer this question.", cited: [] }));
  assert.equal(verdict(found).state, "abstained");
  const saved = toSavedAnswer(found);
  assert.equal(saved.confidence_tier, "LOW");
  assert.deepEqual(saved.citations, []);
  assert.equal(saved.answer, "The sources that were found do not answer this question.");
});

test("a withheld answer shows its reasons and the passages, never its text", () => {
  const found = foundOf(result(), written({ state: "withheld", text: "The answer was withheld.", cited: [], flags: [flag("The draft named no source.", true)] }));
  assert.equal(verdict(found).state, "withheld");
  assert.deepEqual(pointsOf(found), ["The draft named no source."]);
  const saved = toSavedAnswer(found);
  assert.equal(saved.confidence_tier, "LOW");
  assert.match(saved.answer, /^An answer was written and withheld, because it could not be confirmed from the sources\. .*passages.*\n\n> Words of 1/);
  assert.equal(saved.citations.length, 2);
  assert.deepEqual(saved.citation_warnings, []);
});

test("a question that the check of the service refused is refused", () => {
  const found = foundOf(result(), written({ state: "refused", source: "none", text: "Please send only the legal question.", cited: [] }));
  const { state, detail } = verdict(found);
  assert.deepEqual([state, detail], ["refused", "Please send only the legal question."]);
  assert.equal(toSavedAnswer(found).answer, "Please send only the legal question.");
});

test("what the records say stands, whatever became of the explanation", () => {
  const records = result({ answer: RECORDS, gate: { tier: "MEDIUM", reasons: ["Not verified."], top_score: null } });
  const withheld = foundOf(records, written({ state: "withheld", flags: [flag("The draft named no source.", true)] }));
  assert.equal(verdict(withheld).state, "incomplete");
  assert.match(pointsOf(withheld).join(" "), /^Not verified\. An explanation was written and withheld/);
  assert.match(pointsOf(foundOf(records, written({ state: "abstained" }))).join(" "), /do not say more/);
  assert.match(toSavedAnswer(withheld).answer, /^It was repealed\. \[1\]$/);
  const both = toSavedAnswer(foundOf(records, written()));
  assert.match(both.answer, /^It was repealed\. \[1\]\n\nWritten by a language model .*\n\nMurder is punished/);
  assert.equal(both.citations.length, 2, "the records name sources of their own");
});

test("the status of a cited law is one sentence with the number of its source", () => {
  const notices = ["[3] IPC s. 300 is repealed. Repealed on 2024-07-01 by BNS, section 358.", "[12] IPC s. 497 was struck down by the Supreme Court. Struck down on 2018-09-27.", "Without a number."];
  assert.deepEqual(noticesOf({ answer: null, written: kept(notices) }), [
    { number: 3, text: "IPC s. 300 was repealed on 1 July 2024 by BNS, section 358." },
    { number: 12, text: "IPC s. 497 was struck down by the Supreme Court. Struck down on 27 September 2018." },
    { number: null, text: "Without a number." },
  ]);
  assert.deepEqual(noticesOf({ answer: null }), []);
});

test("a repeal that the records have told already is not told again", () => {
  const said = (text: string) => ({ kind: "", statements: [{ text, sources: [], citations: [1] }], diff: [] });
  const notices = ["[1] IPC s. 302 is repealed. Repealed on 2024-07-01 by BNS, section 358."];
  assert.deepEqual(noticesOf({ answer: said("IPC s. 302 is not in force today (24 December 2026): it was repealed on 1 July 2024 by BNS, section 358."), written: kept(notices) }), []);
  assert.equal(noticesOf({ answer: said("IPC s. 302 corresponds to BNS s. 103(1)."), written: kept(notices) }).length, 1);
  assert.equal(noticesOf({ answer: said("IPC s. 30 is not in force: it was repealed on 1 July 2024 by BNS, section 358."), written: kept(notices) }).length, 1);
});

test("a note does not repeat what the records have just told about the copy", () => {
  const copy = "Our copy was downloaded on 22 December 2026. Up to which day it is amended is not recorded here.";
  const answer = { ...RECORDS, statements: [{ text: `COI art. 21: ${copy}`, sources: [], citations: [1] }] };
  const notice = `[1] COI art. 21 comes from a copy without dates: whether it is in force was not checked. ${copy.replace("22 December 2026", "2026-12-22")}`;
  assert.deepEqual(noticesOf({ answer, written: kept([notice]) }), [{ number: 1, text: "COI art. 21 comes from a copy without dates: whether it is in force was not checked." }]);
  assert.match(noticesOf({ answer: null, written: kept([notice]) })[0].text, /not recorded here\.$/);
});

test("a point that the records have told already is not told again", () => {
  const answer = { ...RECORDS, statements: [{ text: "BNS s. 103 was not in force before 1 July 2024.", sources: [], citations: [1] }] };
  const gate = { tier: "LOW", reasons: ["BNS s. 103 was not in force before 2024-07-01.", "The mapping has not been verified."], top_score: null } as const;
  assert.deepEqual(pointsOf({ answer, gate: { ...gate, reasons: [...gate.reasons] } }), ["The mapping has not been verified."]);
  assert.equal(pointsOf({ answer: null, gate: { ...gate, reasons: [...gate.reasons] } }).length, 2);
});

test("passages without an answer do not claim to support one", () => {
  assert.match(verdict(result()).title, /passages/i);
  assert.match(verdict(result({ gate: { tier: "MEDIUM", reasons: [], top_score: 1 } })).title, /passages/i);
  assert.equal(verdict(result({ answer: RECORDS })).title, "Supported by its sources");
});

test("a memo says who wrote the text, names only the sources it cites, and keeps their status and the doubts", () => {
  const found = foundOf(result(), written({ notices: ["[1] BNS s. 1 is repealed. Repealed on 2030-07-01."], flags: [flag("One paragraph names no source.")] }));
  const saved = toSavedAnswer(found);
  assert.equal(saved.answer, "Written by a language model (model-1) from the numbered sources, and checked against them.\n\nMurder is punished with death [1].\n\n- So it is.\n\nBNS s. 1 was repealed on 1 July 2030. [1]");
  assert.deepEqual(saved.citations.map(({ text }) => text), ["[1] Bharatiya Nyaya Sanhita, 2023, s. 1"]);
  assert.deepEqual(saved.citation_warnings, ["One paragraph names no source."]);
  assert.equal(saved.found?.written?.text, "Murder is punished with death [1].\n- So it is.");
  assert.equal(saved.found?.citations.length, 2, "the other sources can still be read");
});
