import assert from "node:assert/strict";
import { test } from "node:test";
import type { SearchResponse } from "../api.ts";
import { complete, inWords, nextQuestions, readings, subjectsOf } from "./follow-up.ts";

type Before = Pick<SearchResponse, "plan" | "answer" | "evidence" | "gate">;
const result = (intent: string, provisions: string[], evidence: string[], answered = true, tier = "HIGH") =>
  ({ gate: { tier }, plan: { intent, provisions }, answer: answered ? { kind: intent, statements: [], diff: [] } : null, evidence: evidence.map((anchor) => ({ anchor })) }) as unknown as Before;

const murder = result("exact_lookup", ["act:IPC:s302"], ["act:IPC:s302", "act:BNS:s103"]);
const compared = result("compare", ["act:CrPC:s154", "act:BNSS:s173"], ["act:CrPC:s154", "act:BNSS:s173"]);
const facts = result("conceptual", [], ["act:BNS:s80", "sc:2011_8_83_104:p25"], false);

test("a question that leans on the one before gets its section named", () => {
  assert.equal(complete("What replaced it?", murder), "What replaced section 302 IPC?");
  assert.equal(complete("Is that section still in force?", murder), "Is section 302 IPC still in force?");
  assert.equal(complete("What is its punishment?", murder), "What is the punishment of section 302 IPC?");
  assert.equal(complete("What changed between them?", murder), "What changed between section 302 IPC and section 103 BNS?");
  assert.equal(complete("What changed between the two?", compared), "What changed between section 154 CrPC and section 173 BNSS?");
});

test("nothing is completed where the subject is open, or the question stands alone", () => {
  assert.equal(complete("What replaced it?", null), null);
  assert.equal(complete("What replaced it?", facts), null, "the facts named no section");
  assert.equal(complete("What replaced it?", compared), null, "it could be either of two");
  assert.equal(complete("What does section 420 IPC say about it?", murder), null);
  assert.equal(complete("Is it a crime to sell lottery tickets?", murder), null);
  assert.equal(complete("Dowry death", murder), null);
});

test("what 'it' and 'them' stand for", () => {
  assert.deepEqual(subjectsOf(murder), { it: { code: "IPC", section: "302" }, them: [{ code: "IPC", section: "302" }, { code: "BNS", section: "103" }] });
  assert.deepEqual(subjectsOf(facts), { it: null, them: [] });
  assert.equal(inWords({ code: "IEA", section: "65B" }), "section 65B of the Evidence Act");
});

test("the next questions name their sections and are never one that was asked", () => {
  assert.deepEqual(nextQuestions(murder, []), ["What changed between IPC 302 and BNS 103?", "Is section 103 BNS in force?", "Supreme Court judgments on section 302 IPC"]);
  assert.ok(!nextQuestions(murder, ["what changed between ipc 302 and bns 103?"]).includes("What changed between IPC 302 and BNS 103?"));
  assert.equal(nextQuestions(facts, [])[0], "What does section 80 BNS say?");
  assert.deepEqual(nextQuestions(result("case_law", [], ["sc:2011_8_83_104:p25"], false), []), []);
});

test("where 'it' can be one of several sections, each of them is offered", () => {
  assert.deepEqual(readings("Is it bailable?", compared), ["Is section 154 CrPC bailable?", "Is section 173 BNSS bailable?"]);
  assert.deepEqual(readings("What replaced it?", facts), ["What replaced section 80 BNS?"]);
  assert.deepEqual(readings("What about dowry death?", compared), []);
  assert.deepEqual(readings("Is it bailable?", null), []);
});

test("nothing goes on from what was not enough for an answer", () => {
  const abstained = result("conceptual", [], ["act:BNSS:s244"], false, "LOW");
  assert.deepEqual(nextQuestions(abstained, []), []);
  assert.deepEqual(readings("Is it bailable?", abstained), []);
});
