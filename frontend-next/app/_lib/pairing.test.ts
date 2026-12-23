import assert from "node:assert/strict";
import test from "node:test";
import { clauseRange, clauseRanges, pairingOf } from "./pairing.ts";
import { crosswalkEntries, type Mapping, rangeText } from "./sections.ts";

const row = (from: string | null, to: string | null, note = ""): Mapping => ({
  id: `${from}-${to}`, from_code: from && "IPC", from_section: from, from_heading: null, to_code: to && "BNS", to_section: to, to_heading: null,
  relation: "modified", note, verified: false,
});
const names = (refs: { section: string }[]) => refs.map((ref) => ref.section);

test("a section that took in several is compared with all of them", () => {
  const rows = ["415", "417", "418", "420"].map((section) => row(section, "318"));
  assert.deepEqual(pairingOf(rows, { code: "IPC", section: "420" }), {
    of: { code: "IPC", section: "420" }, others: [{ ref: { code: "BNS", section: "318" }, clauses: null }], company: ["415", "417", "418"].map((section) => ({ code: "IPC", section })),
  });
  const back = pairingOf(rows, { code: "BNS", section: "318" });
  assert.deepEqual(names(back.others.map((other) => other.ref)), ["415", "417", "418", "420"]);
  assert.deepEqual(back.company, []);
});

test("only the sub-sections that the table names, and those it calls new, belong to a section", () => {
  const rows = [row("322", "117(1)"), row("325", "117(2)"), row(null, "117(3)"), row(null, "117(4)")];
  assert.deepEqual(pairingOf(rows, { code: "IPC", section: "325" }).others[0].clauses, ["(2)", "(3)", "(4)"]);
  assert.deepEqual(pairingOf(rows, { code: "IPC", section: "325" }).company, []);
});

test("a section that nothing else went into is compared as a whole", () => {
  const rows = [row("302", "103(1)"), row(null, "103(2)")];
  assert.equal(pairingOf(rows, { code: "IPC", section: "302" }).others[0].clauses, null);
});

test("the clauses of the old section are told apart too", () => {
  const rows = [row("376(1)", "64"), row("376(2)", "64"), row("376(3)", "65(1)"), row("376AB", "65(2)")];
  const { others } = pairingOf(rows, { code: "IPC", section: "376" });
  assert.deepEqual(others.map(({ ref, clauses }) => [ref.section, clauses]), [["64", null], ["65", ["(1)"]]]);
  assert.deepEqual(pairingOf(rows, { code: "BNS", section: "64" }).others, [{ ref: { code: "IPC", section: "376" }, clauses: ["(1)", "(2)"] }]);
});

test("finds a sub-section with all that hangs from it, or says that it is not there", () => {
  const text = "(1) First. Explanation.—It means this. (2) Second— (a) one; (b) two. (3) Third.";
  const at = (clause: string) => { const range = clauseRange(text, clause); return range && text.slice(range.start, range.end).trim(); };
  assert.equal(at("(1)"), "(1) First. Explanation.—It means this.");
  assert.equal(at("(2)"), "(2) Second— (a) one; (b) two.");
  assert.equal(at("(2)(b)"), "(b) two.");
  assert.equal(at("(7)"), null);
  assert.equal(clauseRanges(text, ["(3)", "(9)"]), null);
  assert.deepEqual(clauseRanges(text, ["(3)", "(1)"])?.map(({ start }) => start), [0, text.indexOf("(3)")]);
});

test("rows that the table lists together make one entry", () => {
  const note = "Grouped in source: 2 old / 2 new sections. Clubbed.";
  const entries = crosswalkEntries([row("302", "103(1)"), ...["503", "506"].flatMap((from) => ["351(1)", "351(2)"].map((to) => row(from, to, note))), row("509", "79")]);
  assert.deepEqual(entries.map(({ old, fresh, grouped, rows }) => [names(old), names(fresh), grouped, rows.length]), [
    [["302"], ["103(1)"], false, 1], [["503", "506"], ["351(1)", "351(2)"], true, 4], [["509"], ["79"], false, 1],
  ]);
});

test("neighbouring sub-sections are drawn together", () => {
  const text = (...sections: string[]) => rangeText(sections.map((section) => ({ code: "BNS" as const, section })));
  assert.equal(text("308(1)", "308(2)", "308(3)", "308(4)"), "308(1) to (4)");
  assert.equal(text("8", "8(3)"), "8 and 8(3)");
  assert.equal(text("326", "327", "328"), "326, 327 and 328");
});
