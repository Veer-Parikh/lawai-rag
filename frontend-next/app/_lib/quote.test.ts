import assert from "node:assert/strict";
import { test } from "node:test";
import { excerpt, locateQuote, quotedIn } from "./quote.ts";

const TEXT = "(1) Whoever commits murder shall be punished with death or  imprisonment for life. (2) When a group of five or more persons commits it, each member is liable.";
const found = (quote: string) => locateQuote(TEXT, quote).map((mark) => TEXT.slice(mark.start, mark.end));

test("finds a quote whatever its spaces, dashes and quotation marks", () => {
  assert.deepEqual(found("death or imprisonment for life."), ["death or  imprisonment for life."]);
  assert.deepEqual(locateQuote("the word “act” denotes—a series", 'word "act" denotes-a').length, 1);
});

test("a cut quote is found part by part", () => {
  assert.deepEqual(found("… punished with death … each member is liable. …"), ["punished with death", "each member is liable."]);
});

test("words that are not there are never marked", () => {
  assert.deepEqual(found("punished with a fine"), []);
  assert.deepEqual(found("punished with death … punished with a fine"), []);
  assert.deepEqual(found(""), []);
});

test("an excerpt starts and ends with a sentence near the marked words", () => {
  const sentence = (name: string) => `The ${name} sentence says something about the matter that was before the court on that day.`;
  const text = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"].map(sentence).join(" ");
  const marks = locateQuote(text, sentence("fifth"));
  const { start, end } = excerpt(text, marks, 100);
  assert.equal(text.slice(start, end).trim(), ["fourth", "fifth", "sixth"].map(sentence).join(" "));
});

test("a short text is shown whole, and a quote is never cut", () => {
  assert.deepEqual(excerpt("Short text.", [], 100), { start: 0, end: 11 });
  const text = "word ".repeat(400);
  const marks = [{ kind: "mark" as const, start: 900, end: 1100 }];
  const { start, end } = excerpt(text, marks, 100);
  assert.ok(start <= 900 && end >= 1100 && start > 700 && end < 1300);
});

test("words are quoted from a source only if one source has them all, in their order", () => {
  const quoted = quotedIn(["Whoever commits murder shall be punished with\ndeath IndiaCode or imprisonment for life, and shall also be liable to fine.", "No other text says this."]);
  assert.equal(quoted("whoever commits murder shall be punished with death or imprisonment for life."), true);
  assert.equal(quoted("Whoever commits murder … shall also be liable to fine"), true);
  assert.equal(quoted("liable to fine … Whoever commits murder"), false);
  assert.equal(quoted("shall also be liable to fine … No other text"), false, "from two sources");
  assert.equal(quoted("theft after dark"), false);
  assert.equal(quoted("…"), false);
});
