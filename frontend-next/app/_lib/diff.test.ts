import assert from "node:assert/strict";
import { test } from "node:test";
import { compareMany, compareTexts, countMarked, redlineParagraphs } from "./diff.ts";

const said = (text: string, marks: { start: number; end: number }[]) => marks.map((mark) => text.slice(mark.start, mark.end));

test("marks only the words that differ", () => {
  const before = "shall be punished with imprisonment for two years, or with fine.";
  const after = "shall be punished with imprisonment for ten years, or with fine.";
  const result = compareTexts(before, after);
  assert.deepEqual(said(before, result?.before ?? []), ["two"]);
  assert.deepEqual(said(after, result?.after ?? []), ["ten"]);
});

test("brackets, punctuation and a new number are not a change of wording", () => {
  const before = "Whoever commits murder shall be punished with death, or 1[imprisonment for life], and shall also be liable to fine.";
  const after = "(1) Whoever commits murder shall be punished with death or imprisonment for life, and shall also be liable to fine. (2) When five or more persons commit it, each is liable.";
  const result = compareTexts(before, after);
  assert.equal(result?.removed, 0);
  assert.deepEqual(said(after, result?.after ?? []), ["(2) When five or more persons commit it, each is liable."]);
});

test("a changed number is always a change", () => {
  const result = compareTexts("which may extend to 7 years", "which may extend to 10 years");
  assert.deepEqual([result?.added, result?.removed], [1, 1]);
});

test("a short run of small words between two changes joins them", () => {
  const result = compareTexts("any clerk or servant of the crown shall answer", "any public official of the State shall answer");
  assert.deepEqual(result?.ops.map((op) => op.kind), ["same", "removed", "added", "same"]);
});

test("the redline holds every word of both texts", () => {
  const before = "Every information relating to the commission of a cognizable offence, if given orally to an officer.";
  const after = "Every information relating to the commission of a cognizable offence, irrespective of the area, may be given orally or by electronic communication to an officer.";
  const ops = compareTexts(before, after)?.ops ?? [];
  const without = (kind: string) => ops.filter((op) => op.kind !== kind).map((op) => op.text).join(" ");
  assert.equal(without("removed"), after);
  assert.equal(without("added"), before);
});

test("the watermark is not a word of the law", () => {
  const result = compareTexts("(b) life; (c) imprisonment", "(b) life; IndiaCode (c) imprisonment");
  assert.deepEqual([result?.added, result?.removed], [0, 0]);
});

test("texts that are too long are refused, not cut", () => {
  const long = (word: string) => Array.from({ length: 4000 }, (_, i) => `${word}${i}`).join(" ");
  assert.equal(compareTexts(long("a"), long("b")), null);
});

test("a section that became two is compared with both", () => {
  const old = "Whoever subjects a woman to cruelty shall be punished. Explanation. Cruelty means wilful conduct.";
  const parts = ["Whoever subjects a woman to cruelty shall be punished.", "For section 85, cruelty means wilful conduct."];
  const result = compareMany([{ text: old }], parts.map((text) => ({ text })));
  assert.deepEqual(result?.after[0], []);
  assert.deepEqual(said(parts[1], result?.after[1] ?? []), ["For section 85,"]);
  assert.deepEqual(said(old, result?.before[0] ?? []), ["Explanation."]);
});

test("a new sub-section that ends like the one before it is marked as a whole", () => {
  const old = "Whoever commits murder shall be punished with death, or imprisonment for life, and shall also be liable to fine.";
  const fresh =
    "(1) Whoever commits murder shall be punished with death or imprisonment for life, and shall also be liable to fine. " +
    "(2) When a group commits murder, each member shall be punished with death or with imprisonment for life, and shall also be liable to fine.";
  const result = compareTexts(old, fresh);
  assert.deepEqual(result?.before, []);
  assert.deepEqual(said(fresh, result?.after ?? []), [fresh.slice(fresh.indexOf("(2)"))]);
});

test("a dropped sentence at the start is marked as a whole", () => {
  const old = "The court may order a fine. The court may order costs.";
  assert.deepEqual(said(old, compareTexts(old, "The court may order costs.")?.before ?? []), ["The court may order a fine."]);
});

test("only the sub-section in question is compared, and its marks stand where they should", () => {
  const fresh = "(1) Cheating is this. (2) Whoever cheats shall be fined heavily. (3) Something else.";
  const scope = [{ start: fresh.indexOf("(2)"), end: fresh.indexOf("(3)") }];
  const result = compareMany([{ text: "Whoever cheats shall be fined." }], [{ text: fresh, scope }]);
  assert.deepEqual(result?.before, [[]]);
  assert.deepEqual(said(fresh, result?.after[0] ?? []), ["heavily."]);
  assert.equal(countMarked(fresh, result?.after[0] ?? []), 1);
});

test("the marks of editors are not words", () => {
  const result = compareTexts("shall be punished with 1[imprisonment for life] 2*** 3***, or fine", "shall be punished with imprisonment for life or fine");
  assert.deepEqual([result?.added, result?.removed, result?.before, result?.after], [0, 0, [], []]);
});

test("a redline breaks at its sub-sections and nowhere else", () => {
  const parts = [
    { kind: "same" as const, text: "(1) Every information under sub-section (1) shall be recorded. (2) A copy shall be given to the informant" },
    { kind: "added" as const, text: "or the victim." },
    { kind: "same" as const, text: "(3)" },
    { kind: "removed" as const, text: "Any person under section (4) of this Code" },
    { kind: "added" as const, text: "Without prejudice to section 175." },
  ];
  const lines = redlineParagraphs(parts);
  assert.deepEqual(lines.map((line) => line.map(({ text }) => text).join(" ")), [
    "(1) Every information under sub-section (1) shall be recorded.",
    "(2) A copy shall be given to the informant or the victim.",
    "(3) Any person under section (4) of this Code Without prejudice to section 175.",
  ]);
  const words = (list: { text: string }[]) => list.map(({ text }) => text).join(" ").split(/\s+/);
  assert.deepEqual(words(lines.flat()), words(parts));
});
