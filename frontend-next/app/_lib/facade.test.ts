import assert from "node:assert/strict";
import { test } from "node:test";
import { countKinds, facadeOf, moveIn, openingAt } from "./facade.ts";
import type { Mapping } from "./sections.ts";

let id = 0;
const row = (from: string | null, to: string | null, relation: Mapping["relation"]): Mapping => ({
  id: `r${(id += 1)}`, from_code: from && "IPC", from_section: from, from_heading: from && `Old ${from}`, to_code: to && "BNS", to_section: to, to_heading: to && `New ${to} [part]`, relation, note: "", verified: false,
});
const ROWS = [row("1", "1", "equivalent"), row("2", "2(1)", "equivalent"), row(null, "2(2)", "new"), row(null, "4", "new"), row("5", null, "omitted"), row("5A", "2(3)", "modified")];

test("every number has an opening, with the ones that the table leaves out", () => {
  assert.deepEqual(facadeOf(ROWS, "BNS").map(({ section, kind }) => `${section} ${kind}`), ["1 same", "2 modified", "3 unnamed", "4 new"]);
  assert.deepEqual(facadeOf(ROWS, "IPC").map(({ section, kind }) => `${section} ${kind}`), ["1 same", "2 same", "3 unnamed", "4 unnamed", "5 gone", "5A modified"]);
  assert.deepEqual(facadeOf(ROWS, "BSA"), []);
});

test("an opening knows its heading and its counterparts", () => {
  const [, two] = facadeOf(ROWS, "BNS");
  assert.equal(two.heading, "New 2(1)");
  assert.deepEqual(two.others.map(({ code, section }) => `${code} ${section}`), ["IPC 2", "IPC 5A"]);
  assert.equal(countKinds(facadeOf(ROWS, "IPC")).unnamed, 2);
});

test("a point and the arrow keys find an opening, and never one that is not there", () => {
  assert.equal(openingAt(10, 4, 0, 0), 0);
  assert.equal(openingAt(10, 4, 0.99, 0.5), 7);
  assert.equal(openingAt(10, 4, 0.99, 0.99), null, "the last line is not full");
  assert.equal(openingAt(10, 4, 1, 0), null);
  assert.equal(moveIn(10, 4, 1, "ArrowDown"), 5);
  assert.equal(moveIn(10, 4, 8, "ArrowDown"), 8);
  assert.equal(moveIn(10, 4, 0, "ArrowLeft"), 0);
  assert.equal(moveIn(10, 4, 3, "End"), 9);
  assert.equal(moveIn(10, 4, 3, "x"), null);
});
