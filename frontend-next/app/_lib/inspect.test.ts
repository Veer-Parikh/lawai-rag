import assert from "node:assert/strict";
import { test } from "node:test";
import { placeName, searchesOf } from "./inspect.ts";

test("a passage is named as a reader would name it", () => {
  assert.equal(placeName("act:IPC:s302"), "IPC 302");
  assert.equal(placeName("act:BNS:s103(2)"), "BNS 103(2)");
  assert.equal(placeName("act:COI:a21"), "Constitution, Article 21");
  assert.equal(placeName("act:it-act-2000:s66"), "IT Act, s. 66");
  assert.equal(placeName("sc:2024_1_114_139:pg2"), "[2024] 1 S.C.R. 114, page 2");
  assert.equal(placeName("sc:2024_1_114_139:p26"), "[2024] 1 S.C.R. 114, para 26");
  assert.equal(placeName("hc:7_26:DLHC010863282025_1_2025-11-06:p18"), "Delhi High Court, 6 November 2025, para 18");
  assert.equal(placeName("doc:lci:report-285:p37"), "Law Commission report 285, page 37");
  assert.equal(placeName("doc:lci:report-289-part-2:p3"), "Law Commission report 289, part 2, page 3");
});

test("a place that is not known keeps the name the service gave it", () => {
  for (const anchor of ["doc:t2:wbja-crosswalk-primer:p4", "sc:odd", "act:IPC:sch1", ""]) assert.equal(placeName(anchor), anchor);
});

const hit = (anchor: string, score = 1, doc_id = "d") => ({ anchor, doc_id, score, stage: "x" });

test("one row for each passage that was ranked, with its place in every search", () => {
  const { searches, rows, others } = searchesOf(
    { bm25: [hit("b"), hit("a")], dense: [hit("a"), hit("c"), hit("a")], statutes: [] },
    [hit("a", 0.9), hit("b", 0.4)],
  );
  assert.deepEqual(searches.map(({ name, found }) => [name, found]), [["dense", 2], ["bm25", 2]]);
  assert.deepEqual(rows.map(({ anchor, score, places }) => [anchor, score, places]), [["a", 0.9, [1, 2]], ["b", 0.4, [null, 1]]]);
  assert.deepEqual(others.map(({ anchor, places }) => [anchor, places]), [["c", [2, null]]]);
});

test("a passage that was ranked twice keeps its better score", () => {
  assert.equal(searchesOf({}, [hit("a", 0.9), hit("b", 0.5), hit("a", 0.1)]).rows[0].score, 0.9);
});

test("the same section in two copies of an Act is two passages", () => {
  const { rows } = searchesOf({ dense: [hit("a", 1, "gazette"), hit("a", 1, "indiacode")] }, [hit("a", 0.5, "indiacode")]);
  assert.deepEqual(rows[0].places, [2]);
});

test("a stored or instant result has no separate lists", () => {
  assert.deepEqual(searchesOf(null, [hit("a")]).searches, []);
  assert.deepEqual(searchesOf({}, []).rows, []);
});
