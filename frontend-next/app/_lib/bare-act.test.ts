import assert from "node:assert/strict";
import { test } from "node:test";
import { type Block, centralLength, illustrated, layoutProvision, pieces, statesFrom } from "./bare-act.ts";

const labels = (text: string) =>
  layoutProvision(text).map((block: Block) => `${"  ".repeat(block.depth)}${block.label ? text.slice(block.label.start, block.label.end) : "·"}`);

const covers = (text: string) => {
  const blocks = layoutProvision(text);
  let at = 0;
  for (const block of blocks) {
    assert.equal(text.slice(at, block.start).trim(), "");
    at = block.end;
  }
  assert.equal(text.slice(at).trim(), "");
};

const MURDER =
  "(1) Whoever commits murder shall be punished with death or imprisonment for life, and shall also be liable to fine. (2) When a group of five or more persons acting in concert commits murder, each member shall be punished under sub-section (1) of this section.";
const PUNISHMENTS =
  "The punishments to which offenders are liable under the provisions of this Sanhita are— (a) Death; (b) Imprisonment for life; (c) Imprisonment, which is of two descriptions, namely:— (1) Rigorous, that is, with hard labour; (2) Simple; (d) Forfeiture of property; (e) Fine; (f) Community Service.";
const EXCEPTIONS =
  "Culpable homicide is murder,— (a) if the act is done with the intention of causing death; or (b) if it is imminently dangerous. Illustrations. (a) A shoots Z. (b) A strikes Z. Exception 1.—It is not murder on grave provocation: Provided that the provocation is not,— (a) sought by the offender; (b) given by a public servant. Explanation.—Whether it was grave is a question of fact.";

test("sub-sections get lines of their own, references do not", () => {
  assert.deepEqual(labels(MURDER), ["(1)", "(2)"]);
  covers(MURDER);
});

test("a numbered list inside a clause is nested in it", () => {
  assert.deepEqual(labels(PUNISHMENTS), ["·", "(a)", "(b)", "(c)", "  (1)", "  (2)", "(d)", "(e)", "(f)"]);
  covers(PUNISHMENTS);
});

test("illustrations, exceptions, provisos and explanations stand apart", () => {
  assert.deepEqual(labels(EXCEPTIONS), [
    "·", "(a)", "(b)", "Illustrations.", "(a)", "(b)", "Exception 1.—", "Provided that", "(a)", "(b)", "Explanation.—",
  ]);
  covers(EXCEPTIONS);
});

test("a proviso to a sub-section is set in with it, and so is its list", () => {
  assert.deepEqual(labels("(1) It is so: Provided that,— (a) this; (b) that. (2) It is not."), ["(1)", "  Provided that", "  (a)", "  (b)", "(2)"]);
});

test("(i) after (h) is a letter, (i) after (a) opens a roman list", () => {
  const letters = "Whoever— (a) x; (b) x; (c) x; (d) x; (e) x; (f) x; (g) x; (h) x; (i) x; (j) x.";
  assert.equal(labels(letters).filter((label) => label.startsWith(" ")).length, 0);
  assert.deepEqual(labels("Whoever— (a) being an officer— (i) within the limits; or (ii) in the premises; or (b) being a servant."), ["·", "(a)", "  (i)", "  (ii)", "(b)"]);
});

test("clauses that are only named open nothing", () => {
  assert.deepEqual(labels("Nothing in clause (a) or clause (b) of sub-section (1), or in section 4(2), applies."), ["·"]);
});

test("the watermark and the stars of an omitted clause do not hide the next one", () => {
  assert.deepEqual(labels("Whoever,— (a) commits it— IndiaCode (i) within the limits; or (b) elsewhere; * * * * * (d) in custody."), ["·", "(a)", "  (i)", "(b)", "(d)"]);
});

test("an amendment's bracket opens with the sub-section it holds", () => {
  const text = "(1) Whoever does it. 2[(2) Whoever repeats it.]";
  assert.deepEqual(layoutProvision(text).map((block) => text.slice(block.start, block.end).trim()), ["(1) Whoever does it.", "2[(2) Whoever repeats it.]"]);
});

test("State amendments are not part of the central text", () => {
  const text = "Whoever does this shall be punished. STATE AMENDMENT Punjab In section 1, omit this.";
  assert.equal(text.slice(0, centralLength(text)).trim(), "Whoever does this shall be punished.");
  assert.equal(centralLength("No such heading."), 16);
});

test("the heading of what comes next in the Act is not part of the section", () => {
  const own = (text: string) => text.slice(0, centralLength(text)).trim();
  for (const [section, heading] of [
    ["shall also be liable to fine.", "CHAPTER XXI OF DEFAMATION"],
    ["to meet such demand.]", "[CHAPTER XXA OF CRUELTY BY HUSBAND"],
    ["in the said Act and Sanhitas.", "PART II CHAPTER II RELEVANCY OF FACTS"],
    ["the summons has been duly served.", "B.—Warrant of arrest"],
    ["or with both. IndiaCode", "Of theft"],
    ["as the case may be, are relevant.", "Admissions"],
  ]) {
    assert.equal(own(`${section} ${heading}`), section.replace(" IndiaCode", ""));
  }
  for (const whole of ["Whoever does it shall be punished.", "It is so: Provided that it is not so.", "of the Code of Criminal Procedure, 1973 (2 of 1974).", "(1) No Court shall— (a) hear it; or (b) try it.", "Rep. by the A. O. 1950."]) {
    assert.equal(own(whole), whole);
  }
});

test("the last words of a text that was cut are no heading", () => {
  const text = "Whoever does this shall be punished. Whoever does it again within three …";
  assert.equal(centralLength(text), text.length);
});

test("a heading before State amendments is left out too", () => {
  const text = "Whoever does this shall be punished. Of theft STATE AMENDMENTS Punjab In section 1, omit this.";
  assert.equal(text.slice(0, centralLength(text)).trim(), "Whoever does this shall be punished.");
  assert.equal(text.slice(statesFrom(text), statesFrom(text) + 16), "STATE AMENDMENTS");
});

test("the watermark is not shown, every other character is", () => {
  const text = "(b) Imprisonment for life; IndiaCode (c) Imprisonment";
  const shown = pieces(text, { start: 0, end: text.length }, [{ kind: "mark", start: 4, end: 30 }]);
  assert.equal(shown.map((piece) => text.slice(piece.start, piece.end)).join(""), "(b) Imprisonment for life; (c) Imprisonment");
  assert.equal(shown.some((piece) => piece.kind === "mark"), true);
});

test("an empty text has no blocks", () => {
  assert.deepEqual(layoutProvision(""), []);
});

test("a list under Illustrations is part of them, and ends with them", () => {
  const text = "(1) Whoever does it is punished. Illustrations (a) A does it. (b) B does not. (2) Whoever helps is punished too.";
  const blocks = layoutProvision(text);
  const small = illustrated(blocks);
  assert.deepEqual(blocks.map((block, index) => [text.slice(block.start, block.start + 4).trim(), small[index]]), [
    ["(1)", false], ["Illu", true], ["(a)", true], ["(b)", true], ["(2)", false],
  ]);
});

test("two numbers in a row stay on one line, and the list goes on below them", () => {
  const text = "(1) Every investigation shall be completed. (2) (i) As soon as it is completed, the officer shall forward a report. (ii) The officer shall also tell the informant. (3) Where a superior officer has been appointed, so be it.";
  const blocks = layoutProvision(text);
  assert.deepEqual(blocks.map(({ label, depth }) => [text.slice(label?.start, label?.end), depth]), [["(1)", 0], ["(2)", 0], ["(ii)", 1], ["(3)", 0]]);
  assert.match(text.slice(blocks[1].start, blocks[1].end), /^\(2\) \(i\) As soon/);
});

test("illustrations to several sub-sections are one list", () => {
  const text = "(1) One trial for each. (3) The same for more. Illustrations to sub-section (1) (a) A rescues B. (h) A threatens B. Illustrations to sub-section (3) (i) A strikes B. (j) A stolen sack. Illustration to sub-section (4) (k) A robs B.";
  const lettered = text.replace("(h)", "(b)").replace("(i)", "(c)").replace("(j)", "(d)").replace("(k)", "(e)");
  const blocks = layoutProvision(lettered);
  assert.deepEqual(blocks.map(({ label }) => lettered.slice(label?.start, label?.end)), [
    "(1)", "(3)", "Illustrations to sub-section (1)", "(a)", "(b)", "Illustrations to sub-section (3)", "(c)", "(d)", "Illustration to sub-section (4)", "(e)",
  ]);
  assert.deepEqual([...new Set(blocks.slice(3).filter(({ kind }) => kind === "item").map(({ depth }) => depth))], [1]);
  assert.equal(illustrated(blocks).filter(Boolean).length, 8);
});

