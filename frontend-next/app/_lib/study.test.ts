import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { msText, parseCsv, readStudy, shareText } from "./study.ts";

const file = (name: string) => readFileSync(new URL(`../../../reports/ann/${name}.csv`, import.meta.url), "utf8");
const files = { qdrant: file("qdrant"), faiss: file("faiss"), filters: file("filters") };
const study = readStudy(files);
const about = (value: number, digits = 1) => Number(value.toFixed(digits));

test("a table that was cut short is an error, not a chart", () => {
  assert.deepEqual(parseCsv("a,b\r\n1,\r\n2,x\r\n"), [{ a: "1", b: "" }, { a: "2", b: "x" }]);
  assert.throws(() => parseCsv("a,b\n1,2\n3"), /Line 3 has 1 cells and not 2/);
  assert.throws(() => readStudy({ ...files, qdrant: files.qdrant.replaceAll("turbo4", "other") }), /No row with/);
});

test("the page has the numbers of ADR-0016", () => {
  const { passages, sample, chosen, before, curves } = study;
  assert.deepEqual([passages, sample], [1_727_743, 300_000]);
  assert.deepEqual([chosen.effort, about(chosen.found), about(chosen.ms), Math.round(curves.chosen.memory)], [256, 95.5, 5.6, 738]);
  assert.deepEqual([before.effort, about(before.found), about(before.ms), Math.round(curves.before.memory)], [128, 88.8, 5.8, 2909]);
  assert.deepEqual(curves.bytes.points.map(({ effort, found }) => [effort, about(found)]), [[64, 90.7], [128, 92.2], [256, 95.4], [512, 98]]);
  assert.equal(Math.round(curves.chosen.build! / 60), 24);
  assert.equal(curves.before.build, null);
});

test("each copy is compared with the originals on the same graph", () => {
  assert.deepEqual(study.copies.map(({ kind, memory, alone, again }) => [kind, Math.round(memory), alone && about(alone), about(again)]), [
    ["none", 484, null, 95.6], ["int8", 139, 89.3, 96.2], ["turbo4", 82, 89.1, 96.4], ["binary2", 60, 45.1, 85.4], ["binary", 45, 27.6, 61.9],
  ]);
});

test("a graph is told by its links and the care it was built with", () => {
  assert.deepEqual(study.graphs.map((row) => row.map(({ links, care, found, seconds }) => [links, care, about(found), Math.round(seconds)])), [
    [[8, 64, 77.7, 22], [8, 128, 81.1, 42], [8, 256, 82, 78]],
    [[16, 64, 84.1, 30], [16, 128, 87, 62], [16, 256, 90, 122]],
    [[32, 64, 86.7, 35], [32, 128, 90.6, 78], [32, 256, 92.3, 163]],
  ]);
});

test("the three kinds of index, and comparing everything", () => {
  const { graph, cells, codes, all } = study.families;
  const best = ({ points, memory }: typeof graph) => [about(points.at(-1)!.found), about(points.at(-1)!.ms), Math.round(memory)];
  assert.deepEqual([best(graph), best(cells), best(codes)], [[94.3, 2.2, 542], [89.3, 2.9, 465], [87.6, 3, 33]]);
  assert.deepEqual([Math.round(all.ms), Math.round(all.memory)], [41, 461]);
});

test("filters in the order of how much they keep, in the three ways to apply them", () => {
  assert.deepEqual(study.filters.map(({ kind, kept }) => [kind, kept]), [["act", 1740], ["statutes", 13_096], ["cites_302", 182_750], ["judgments", 1_696_287], ["in_force", 1_724_812]]);
  const { during, after, acorn } = study.filters[2];
  assert.deepEqual([about(during.found), Math.round(during.ms), about(after.found), about(acorn.found), Math.round(acorn.ms)], [94.2, 20, 73.2, 99.8, 278]);
  assert.deepEqual([about(study.filters[0].after.found), about(study.filters[0].after.returned)], [17.6, 4.6]);
});

test("figures are rounded as in the documents", () => {
  // (7.55).toFixed(1) is 7.5, since the number is stored as 7.5499…
  assert.deepEqual([msText(7.55), msText(5.57), msText(277.76), shareText(95.48), shareText(99.96), shareText(100)], ["7.6 ms", "5.6 ms", "278 ms", "95.5%", "99.9%", "100%"]);
});

test("the live index is shown once it was measured with the chosen settings", () => {
  const [head, ...rows] = files.qdrant.trim().split(/\r?\n/);
  const again = rows.find((row) => /,ann_1727743_\w+,1727743,32,256,turbo4,.*,256,True,2\.0,50,/.test(row))!.replace(/ann_1727743_\w+/, "chunks_v1").replace("turbo4,1,", "turbo4,3,").replace("0.9554", "0.9561");
  const measured = readStudy({ ...files, qdrant: [head, ...rows, again].join("\n") });
  assert.deepEqual([about(measured.live!.found, 2), measured.live!.parts], [95.61, 3]);
  // The curves stay those of the study, whatever is added for the live index.
  assert.deepEqual(measured.curves, study.curves);
});
