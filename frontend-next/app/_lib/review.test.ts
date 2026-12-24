import assert from "node:assert/strict";
import { test } from "node:test";
import { ACTS_COVERED } from "./filters.ts";
import { notACase, placeOf, readPlaces, typedPlace } from "./review.ts";

const read = (text: string) => readPlaces(text).anchors;

test("places are typed as a lawyer names them", () => {
  assert.deepEqual(read("BNS 103(2)"), ["act:BNS:s103(2)"]);
  assert.deepEqual(read("u/s 498-A IPC; section 65B of the Evidence Act"), ["act:IPC:s498A", "act:IEA:s65B"]);
  assert.deepEqual(read("Article 21, Art. 20(3) and article 14 of the Constitution of India"), ["act:COI:a21", "act:COI:a20(3)", "act:COI:a14"]);
  assert.deepEqual(read("IT Act 66D\ns. 138 Negotiable Instruments Act"), ["act:it-act-2000:s66D", "act:ni-act-1881:s138"]);
});

test("a number without an Act belongs to the Act before it", () => {
  assert.deepEqual(read("BNS 103, 104 and 105(1)"), ["act:BNS:s103", "act:BNS:s104", "act:BNS:s105(1)"]);
  assert.deepEqual(read("Article 21, 22"), ["act:COI:a21", "act:COI:a22"]);
  assert.deepEqual(readPlaces("103, BNS 104"), { anchors: ["act:BNS:s104"], unread: ["103"] });
});

test("a page of this site can be pasted, and so can the name of a document", () => {
  assert.deepEqual(read("http://localhost:3000/judgment/sc:2024_1_114_139#p26"), ["sc:2024_1_114_139"]);
  assert.deepEqual(read("https://law.example/law/BNSS/173?on=2025-01-01"), ["act:BNSS:s173"]);
  assert.deepEqual(read("sc:1983_2_690_713, act:BNS:s103(1), doc:lci:report-262"), ["sc:1983_2_690_713", "act:BNS:s103(1)", "doc:lci:report-262"]);
});

test("what cannot be read is named and never guessed", () => {
  assert.deepEqual(readPlaces("/judgment/sc%3"), { anchors: [], unread: ["/judgment/sc%3"] });
  assert.deepEqual(readPlaces("/law/BNS/10%"), { anchors: [], unread: ["/law/BNS/10%"] });
  assert.deepEqual(readPlaces("BNS 103, the usual ones, murder 302"), { anchors: ["act:BNS:s103"], unread: ["the usual ones", "murder 302"] });
  assert.deepEqual(readPlaces("  ,; "), { anchors: [], unread: [] });
  assert.deepEqual(read("BNS 103, bns 103"), ["act:BNS:s103"]);
});

test("what was typed comes back in the same words", () => {
  for (const anchor of ["act:BNS:s103(2)", "act:IEA:s65B", "act:COI:a21", "act:it-act-2000:s66D", "sc:1983_2_690_713"]) assert.deepEqual(read(typedPlace(anchor)), [anchor]);
  for (const { code } of ACTS_COVERED.filter(({ code }) => code !== "COI")) assert.deepEqual(read(typedPlace(`act:${code}:s7`)), [`act:${code}:s7`]);
});

test("a source stands for its section, or for the whole judgment", () => {
  assert.equal(placeOf("sc:2024_1_114_139:pg2"), "sc:2024_1_114_139");
  assert.equal(placeOf("act:BNS:s103(1)"), "act:BNS:s103(1)");
  assert.equal(placeOf("act:COI:a21"), "act:COI:a21");
  for (const other of ["act:ni-act-1881:sch:pg2", "act:BNS:preamble", null]) assert.equal(placeOf(other), null, "what cannot be typed is not offered");
});

test("a report becomes a test case only with a shared question and something to expect", () => {
  assert.match(notACase({ question: null }, { anchors: ["act:BNS:s103"], abstain: false }), /not shared/);
  assert.match(notACase({ question: "What is murder?" }, { anchors: [], abstain: false }), /expected/);
  assert.equal(notACase({ question: "What is murder?" }, { anchors: ["act:BNS:s103"], abstain: false }), "");
  assert.equal(notACase({ question: "Murder in Texas" }, { anchors: [], abstain: true }), "");
});
