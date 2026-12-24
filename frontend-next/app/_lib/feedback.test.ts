import assert from "node:assert/strict";
import { test } from "node:test";
import type { ChatAnswer, ChatFound } from "../api.ts";
import type { Authority } from "./evidence.ts";
import { toFeedback } from "./feedback.ts";

const result = { plan: { steps: [] }, gate: { tier: "HIGH", reasons: [], top_score: 1 }, model: "model-1", prompt_version: "v1", config_hash: "abc" } as unknown as ChatFound;
const written = (extra: Partial<ChatAnswer> = {}) => ({ state: "answered", source: "llm", text: "Murder is punished [1].", ...extra }) as ChatAnswer;
const source = (label: string, anchor: string | null) => ({ label, item: anchor && { anchor }, status: anchor && "in_force", citation: { anchor: "act:BNS:s358" } }) as unknown as Authority;

test("a report names the answer that it is about, and keeps the words to itself unless they are shared", () => {
  const turn = { question: "What is murder?", sent: "What is murder?", result, written: written() };
  const secret = toFeedback(turn, [source("BNS s. 103", "act:BNS:s103"), source("BNS s. 358", null)], { kind: "wrong_source", comment: "  Not this one. " });
  assert.deepEqual(secret, {
    query: "What is murder?", kind: "wrong_source", comment: "Not this one.", share_question: false, answer: null,
    sources: [{ label: "BNS s. 103", anchor: "act:BNS:s103", status: "in_force" }, { label: "BNS s. 358", anchor: "act:BNS:s358", status: null }],
    tier: "HIGH", state: "answered", model: "model-1", prompt_version: "v1", config_hash: "abc",
  });
  assert.equal(toFeedback(turn, [], { kind: "stale_status", share: true }).answer, "Murder is punished [1].");
});

test("a shared report has what the records said too, once", () => {
  const told = { ...result, answer: { statements: [{ text: "IPC s. 302 is not in force.", citations: [1, 3] }], diff: [] } } as unknown as ChatFound;
  const answer = (final: ChatAnswer | null) => toFeedback({ question: "x", sent: "x", result: told, written: final }, [], { kind: "stale_status", share: true }).answer;
  assert.equal(answer(written()), "IPC s. 302 is not in force. [1] [3]\n\nMurder is punished [1].");
  assert.equal(answer(written({ source: "records", text: "IPC s. 302 is not in force. [1][3]" })), "IPC s. 302 is not in force. [1][3]");
  assert.equal(answer(null), "IPC s. 302 is not in force. [1] [3]");
});

test("a follow-up is shared with the question that it stands for, or it could not become a test case", () => {
  const completed = { ...result, plan: { steps: [{ name: "rewrite", detail: "Is section 103 BNS bailable?" }] } } as unknown as ChatFound;
  const turn = { question: "Is it bailable?", sent: "Is it bailable?", result: completed, written: written({ text: "No [1]." }) };
  const shared = toFeedback(turn, [], { kind: "poor_explanation", share: true });
  assert.equal(shared.query, "Is section 103 BNS bailable?");
  assert.equal(shared.answer, "The question was typed as “Is it bailable?”.\n\nNo [1].");
  const secret = toFeedback(turn, [], { kind: "poor_explanation" });
  assert.deepEqual([secret.query, secret.answer], ["Is it bailable?", null], "the service finds the answer by the words that it was sent");
});

test("what the records answered was answered, whatever became of the explanation", () => {
  const told = { ...result, answer: { statements: [{ text: "Repealed.", citations: [1] }], diff: [] } } as unknown as ChatFound;
  assert.equal(toFeedback({ question: "x", sent: "x", result: told, written: null }, [], { kind: "stale_status" }).state, "answered");
});

test("no model is named for an answer that none has written", () => {
  for (const [final, state] of [[written({ source: "records" }), "answered"], [written({ source: "none", state: "abstained" }), "abstained"], [null, null]] as const) {
    const report = toFeedback({ question: "x", sent: "x", result, written: final }, [], { kind: "helpful" });
    assert.deepEqual([report.state, report.model, report.prompt_version, report.comment], [state, null, null, null]);
  }
  assert.equal(toFeedback({ question: "x", sent: "x", result, written: written({ source: "cache" }) }, [], { kind: "helpful" }).model, "model-1");
});

test("nothing is longer than the service takes", () => {
  const long = toFeedback({ question: "x", sent: "x", result, written: written({ text: "x".repeat(20_000) }) }, Array.from({ length: 40 }, () => source("y".repeat(400), "a")), { kind: "helpful", share: true });
  assert.deepEqual([long.answer?.length, long.sources.length, long.sources[0].label.length], [12_000, 30, 300]);
});
