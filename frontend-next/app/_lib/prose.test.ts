import assert from "node:assert/strict";
import { test } from "node:test";
import { markdown, proseOf } from "./prose.ts";

const always = () => true;
const read = (text: string, known = [1, 2, 3], quoted: ((words: string) => boolean) | null = always) => proseOf(text, known, quoted).map(({ list, items }) => [list ? "list" : "text", ...items]);

test("paragraphs, lists and the numbers of the sources", () => {
  assert.deepEqual(read("Murder is punished with death [1].\n\nThe elements are:\n- intention [2];\n- death [1][3].\n\nIt was section 302 before."), [
    ["text", ["Murder is punished with death. ", 1]],
    ["text", ["The elements are:"]],
    ["list", ["intention; ", 2], ["death. ", 1, 3]],
    ["text", ["It was section 302 before."]],
  ]);
});

test("a number follows the stop, as a note does, and the next sentence follows the number", () => {
  assert.deepEqual(read("It is an offence [1]. The court held so [2][3], and said why. [1]"), [["text", ["It is an offence. ", 1, " The court held so, ", 2, 3, " and said why. ", 1]]]);
  assert.deepEqual(read("[1] says so."), [["text", [1, " says so."]]]);
});

test("a number that is no source stays in the words", () => {
  assert.deepEqual(read("See the report [9] and [1999] 2 S.C.R. 10 [2]."), [["text", ["See the report [9] and [1999] 2 S.C.R. 10. ", 2]]]);
});

test("words of a source stand apart, once they have been checked", () => {
  const text = "The Act says: “Whoever commits murder shall be punished” [1]. It speaks of “culpable homicide” and of \"death or imprisonment for life\" [2].";
  assert.deepEqual(read(text), [["text", [
    "The Act says: ", { quote: "Whoever commits murder shall be punished" }, ". ", 1, " It speaks of “culpable homicide” and of ", { quote: "death or imprisonment for life" }, ". ", 2,
  ]]]);
  assert.deepEqual(read(text, [1, 2], null)[0][1], ["The Act says: “Whoever commits murder shall be punished”. ", 1, " It speaks of “culpable homicide” and of \"death or imprisonment for life\". ", 2]);
});

test("words in quotation marks that no source has are not set as words of the law", () => {
  assert.deepEqual(read("You asked about “theft after dark”. It is “theft in a dwelling house” [1].", [1], (words) => words !== "theft after dark"), [
    ["text", ["You asked about “theft after dark”. It is ", { quote: "theft in a dwelling house" }, ". ", 1]],
  ]);
});

test("a number inside of a quotation is a number, and what stands between two quotations is none", () => {
  assert.deepEqual(read("It says “whoever commits [1] such a murder” there."), [["text", ["It says “whoever commits ", 1, " such a murder” there."]]]);
  assert.deepEqual(read('"One two three" is not the same as "four five six".'), [["text", [{ quote: "One two three" }, " is not the same as ", { quote: "four five six" }, "."]]]);
});

test("while it is written, half a number is not shown yet", () => {
  assert.deepEqual(read("Murder is punished [", [1], null), [["text", ["Murder is punished"]]]);
  assert.deepEqual(read("Murder is punished [1", [1], null), [["text", ["Murder is punished"]]]);
  assert.deepEqual(read("Murder is punished [1]", [1], null), [["text", ["Murder is punished ", 1]]]);
  assert.deepEqual(read("The elements are:\n-", [1], null), [["text", ["The elements are:"]]]);
  assert.deepEqual(read("", [1], null), []);
  assert.deepEqual(read("It ends with [1", [1]), [["text", ["It ends with [1"]]], "what is finished stays as it is");
});

test("for a memo, paragraphs have an empty line between them and the items of a list have none", () => {
  assert.equal(markdown("One [1].\nTwo:\n- a [1];\n- b.\n\n\nThree."), "One [1].\n\nTwo:\n\n- a [1];\n- b.\n\nThree.");
});
