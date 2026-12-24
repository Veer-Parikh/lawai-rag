import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { mender, mendTable } from "./broken-words.ts";

const row = (from: string | null, to: string | null, note = "") => ({ from_heading: from, to_heading: to, note });
const REAL = (JSON.parse(readFileSync(new URL("../../../src/bharat_law/legal/data/crosswalk.json", import.meta.url), "utf8")) as { rows: ReturnType<typeof row>[] }).rows;

test("a broken word is joined, a compound is not", () => {
  const mended = mendTable([
    row("Abetting commi-ssion of offence", "Commission of offence"), row("Act done with-out consent", "Without consent"), row(null, "Escape negli-gently suffered", "Suffered negligently, not intentionally"),
  ]);
  assert.deepEqual(mended.map(({ from_heading, to_heading }) => from_heading ?? to_heading), ["Abetting commission of offence", "Act done without consent", "Escape negligently suffered"]);
  // Nobody can say from the table alone that this one is broken, so it is named by hand.
  assert.equal(mendTable([row("Wrongful suppre-ssing of a riot", null)])[0].from_heading, "Wrongful suppressing of a riot");
  // "Nonappearance" is itself a slip of the table.
  assert.equal(mendTable([row("Non-appearance of complainant", "Nonappearance")])[0].from_heading, "Non-appearance of complainant");
});

test("what the print left behind is taken out", () => {
  assert.deepEqual(mendTable([row("Information as to non- cognizable cases", "Power to empower officer -in-charge"), row("Mischief _______ Mischief causing damage", "Forgery ________", "Through audio- video means")]), [
    row("Information as to non-cognizable cases", "Power to empower officer-in-charge"), row("Mischief Mischief causing damage", "Forgery", "Through audio-video means"),
  ]);
});

test("a text that quotes the table is mended with its words", () => {
  const mend = mender(mendTable(REAL));
  assert.equal(mend("Putting a person in fear of death for extor-tion"), "Putting a person in fear of death for extortion");
  assert.equal(mend("Repealed by BNS, section 358."), "Repealed by BNS, section 358.");
  assert.equal(mender([])("extor-tion"), "extor-tion");
});

test("nothing is broken in the real table, and every compound in it is one", () => {
  const texts = mendTable(REAL).flatMap(({ from_heading, to_heading, note }) => [from_heading ?? "", to_heading ?? "", note]);
  const compounds = new Set(texts.flatMap((text) => text.toLowerCase().match(/[a-z]+(?:-[a-z]+)+/g) ?? []));
  assert.deepEqual([...compounds].sort(), [
    "audio-video", "bail-bond", "bank-notes", "co-operation", "court-martial", "courts-martial", "cross-examination", "currency-notes", "cyber-crimes", "e-fir", "examination-in-chief",
    "extra-territorial", "first-aid", "first-time", "house-breaking", "house-trespass", "life-convict", "non-appearance", "non-application", "non-attendance", "non-bailable", "non-cognizable",
    "non-compliance", "non-payment", "offence-section", "officer-in-charge", "one-fourth", "one-half", "one-third", "powers-of-attorney", "riot-if", "search-warrant", "search-warrants", "show-cause",
    "stamp-law", "sub-registrar", "sub-section", "sub-sections", "successors-in-office", "summons-cases", "title-deeds", "twenty-four", "warrant-cases",
  ]);
  // A dash between two headings has a space on both sides; a hyphen has none.
  assert.deepEqual(texts.filter((text) => /__|[a-z]- [a-z]|[a-z] -[a-z]/i.test(text)), []);
});
