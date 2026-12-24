import assert from "node:assert/strict";
import { test } from "node:test";
import {
  baseSection, compareSections, counterparts, crosswalkEntries, entryMatches, insertedLater, listSections, type Mapping, nameAct, parseSection, rowNote, sectionIndex, suggest,
} from "./sections.ts";

const row = (from: string | null, to: string | null, extra: Partial<Mapping> = {}): Mapping => {
  const [from_code, from_section] = from?.split(" ") ?? [null, null];
  const [to_code, to_section] = to?.split(" ") ?? [null, null];
  return {
    id: `${from}-${to}`, from_code, from_section, from_heading: null, to_code, to_section, to_heading: null,
    relation: to ? (from ? "equivalent" : "new") : "omitted", note: "", verified: false, ...extra,
  };
};

const ROWS = [
  row("IPC 302", "BNS 103(1)", { from_heading: "Punishment for murder", to_heading: "Punishment for murder" }),
  row(null, "BNS 103(2)", { to_heading: "Punishment for murder [Mob Lynching]" }),
  row("IPC 304B", "BNS 80", { from_heading: "Dowry death", to_heading: "Dowry death" }),
  row("IPC 498A", "BNS 85", { relation: "modified" }),
  row("IPC 498A", "BNS 86"),
  row("IPC 497", null, { from_heading: "Adultery" }),
  row("CrPC 302", "BNSS 339", { from_heading: "Permission to conduct prosecution" }),
];

test("reads the ways people write a section", () => {
  const read = (text: string) => {
    const { code, section, clause } = parseSection(text);
    return `${code ?? "?"} ${section ?? "?"}${clause}`;
  };
  assert.equal(read("IPC 302"), "IPC 302");
  assert.equal(read("302 ipc"), "IPC 302");
  assert.equal(read("u/s 498-A IPC"), "IPC 498A");
  assert.equal(read("bns103(2)"), "BNS 103(2)");
  assert.equal(read("section 173 (1) of the BNSS"), "BNSS 173(1)");
  assert.equal(read("s. 65 B, Indian Evidence Act"), "IEA 65B");
  assert.equal(read("Cr.P.C. 154"), "CrPC 154");
  assert.equal(read("Bharatiya Nagarik Suraksha Sanhita 35"), "BNSS 35");
  assert.equal(read("302"), "? 302");
});

test("keeps other words apart, and takes no section from a year", () => {
  assert.deepEqual(parseSection("dowry death"), { code: null, section: null, clause: "", words: "dowry death" });
  assert.equal(parseSection("Evidence Act 1872").section, null);
  assert.equal(parseSection("BNSS bail").words, "bail");
  assert.equal(parseSection("").words, "");
});

test("BNSS is never read as BNS", () => {
  assert.equal(parseSection("BNSS 103").code, "BNSS");
  assert.equal(parseSection("BNS 103").code, "BNS");
});

test("sections sort by number, then by the letters of later insertions", () => {
  assert.deepEqual(["66", "65B", "9", "65", "65A", "103(2)", "103(1)"].sort(compareSections), ["9", "65", "65A", "65B", "66", "103(1)", "103(2)"]);
  assert.equal(baseSection("376(1)(a)"), "376");
  assert.equal(listSections(["85", "86"]), "85 and 86");
  assert.equal(listSections(["1", "2", "3", "4", "5", "6"]), "1, 2, 3 and 3 more");
});

test("an old section leads to every new one that took it over", () => {
  const found = counterparts(ROWS, { code: "IPC", section: "498A" });
  assert.deepEqual(found?.refs.map((ref) => ref.section), ["85", "86"]);
  assert.equal(found?.alone, false);
});

test("omitted, new and unknown are three different answers", () => {
  assert.equal(counterparts(ROWS, { code: "IPC", section: "497" })?.alone, true);
  assert.deepEqual(counterparts(ROWS, { code: "BNS", section: "103" })?.refs, [{ code: "IPC", section: "302" }]);
  assert.equal(counterparts(ROWS, { code: "IPC", section: "138A" }), null);
});

test("302 and 304 never share an answer", () => {
  assert.deepEqual(counterparts(ROWS, { code: "IPC", section: "302" })?.refs.map((ref) => ref.section), ["103(1)"]);
  assert.equal(counterparts(ROWS, { code: "IPC", section: "304" }), null);
});

test("a note says only what the relation does not say already", () => {
  const read = (note: string) => rowNote({ note });
  for (const empty of ["", "No change", "No change.", "Deleted", "New Provision", "Grouped in source: IPC 63, 64. No change."]) assert.equal(read(empty), "", empty);
  assert.equal(read("Altered Provision In Section 361 IPC, age difference has been removed."), "In Section 361 IPC, age difference has been removed.");
  assert.equal(read("Altered provision Moveable property now includes incorporeal property"), "Moveable property now includes incorporeal property");
  assert.equal(read("New Provision [NOT NOTIFIED] In case of death by rash driving"), "[NOT NOTIFIED] In case of death by rash driving");
  assert.equal(read("New Provision pertaining to Mob Lynching"), "New Provision pertaining to Mob Lynching");
  assert.equal(read("Minor change in wording"), "Minor change in wording");
});

test("a bare number offers every Act that has it", () => {
  const index = sectionIndex(ROWS);
  assert.deepEqual(suggest(index, "302").map((entry) => entry.code), ["IPC", "CrPC"]);
  assert.deepEqual(suggest(index, "ipc 30").map((entry) => entry.section), ["302", "304B"]);
  assert.deepEqual(suggest(index, "dowry").map((entry) => `${entry.code} ${entry.section}`), ["IPC 304B", "BNS 80"]);
  assert.deepEqual(suggest(index, "zebra"), []);
});

test("a section takes the heading of its first clause", () => {
  assert.equal(sectionIndex(ROWS).find((entry) => entry.code === "BNS" && entry.section === "103")?.heading, "Punishment for murder");
});

test("a lettered old section was put in later", () => {
  assert.equal(insertedLater({ code: "IPC", section: "498A" }), true);
  assert.equal(insertedLater({ code: "IPC", section: "498" }), false);
  assert.equal(insertedLater({ code: "BNS", section: "103" }), false);
});

test("the crosswalk filter reads a section, an Act, a clause and words", () => {
  const row = { id: "r", from_code: "IPC", from_section: "302", from_heading: "Punishment for murder", to_code: "BNS", to_section: "103(1)", to_heading: "Punishment for murder", relation: "equivalent" as const, note: "No change", verified: false };
  const [entry] = crosswalkEntries([row]);
  const finds = (typed: string) => entryMatches(entry, parseSection(typed));
  for (const typed of ["302", "30", "BNS 103", "103(1)", "murder", "ipc murder", "punish mur", ""]) assert.equal(finds(typed), true, typed);
  for (const typed of ["303", "BNS 302", "IPC 103", "103(2)", "theft", "CrPC", "302 theft"]) assert.equal(finds(typed), false, typed);
});

test("an Act is put next to the section it belongs to", () => {
  assert.equal(nameAct("What is the punishment under section 302?", "IPC"), "What is the punishment under section 302 IPC?");
  assert.equal(nameAct("explain 103(2) please", "BNS"), "explain 103(2) BNS please");
  assert.deepEqual(parseSection(nameAct("section 41A", "CrPC")), { code: "CrPC", section: "41A", clause: "", words: "" });
});
