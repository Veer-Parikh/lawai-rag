import assert from "node:assert/strict";
import test from "node:test";
import { linesOf, nearestLine, sectionPlace, sectionScale } from "./concordance.ts";
import type { SectionRef } from "./sections.ts";

const ipc = (section: string): SectionRef => ({ code: "IPC", section });
const bns = (section: string): SectionRef => ({ code: "BNS", section });
const scale = sectionScale([ipc("1"), ipc("101")]);

test("a lettered section stands between its neighbours", () => {
  assert.ok(sectionPlace("498") < sectionPlace("498A") && sectionPlace("498A") < sectionPlace("499"));
});

test("the ruler runs from the first to the last section, without crowded ticks", () => {
  assert.equal(scale.place(ipc("1")), 0);
  assert.equal(scale.place(ipc("51")), 50);
  assert.equal(scale.place(ipc("101(2)")), 100);
  assert.deepEqual(sectionScale([ipc("511")]).ticks, [1, 100, 200, 300, 400, 511]);
  assert.deepEqual(sectionScale([bns("358")]).ticks, [1, 100, 200, 300, 358]);
});

test("the nearest line is found along its whole length, and stubs only at their own ruler", () => {
  const entry = (id: string, old: SectionRef[], fresh: SectionRef[]) => ({ id, old, fresh, rows: [], grouped: false });
  const lines = linesOf([entry("crossing", [ipc("1")], [bns("101")]), entry("dropped", [ipc("81")], []), entry("new", [], [bns("21")])], scale, scale);
  assert.equal(nearestLine(lines, 50, 50, 5)?.id, "crossing");
  assert.equal(nearestLine(lines, 80, 5, 5)?.id, "dropped");
  assert.equal(nearestLine(lines, 80, 50, 5), null);
  assert.equal(nearestLine(lines, 20, 95, 5)?.id, "new");
});
