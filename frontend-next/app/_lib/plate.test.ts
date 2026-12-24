import assert from "node:assert/strict";
import { test } from "node:test";
import type { Authority } from "./evidence.ts";
import { plateOf } from "./plate.ts";

const source = (patch: object) => ({ number: 1, kind: "statute", from: "", section: "", title: "", label: "", reference: "", ref: null, citation: null, item: null, ...patch }) as unknown as Authority;
const said = (patch: object) => { const { big, small, domain, withdrawn, quiet } = plateOf(source(patch)); return [big, small, domain, withdrawn && "withdrawn", quiet && "quiet"].filter(Boolean).join(" "); };

test("a source is called what a lawyer calls it", () => {
  assert.equal(said({ ref: { code: "BNS", section: "103" }, item: { status: "in_force" } }), "103 BNS offences");
  assert.equal(said({ ref: { code: "IEA", section: "65B" }, item: { status: "repealed" } }), "65B IEA evidence withdrawn");
  assert.equal(said({ from: "POCSO ACT 2012", section: "6", item: { status: "consolidated_text" } }), "6 POCSO other");
  assert.equal(said({ kind: "judgment", from: "Supreme Court of India, 14 June 2011", citation: { kind: "judgment", issued_on: "2011-06-14" } }), "2011 SC other");
  assert.equal(said({ kind: "judgment", from: "Delhi High Court", reference: "[2024] 1 HCR (DEL) 5" }), "2024 High Ct other");
  assert.equal(said({ kind: "explanatory", title: "Law Commission of India, Report No. 282: Amendment in Section 154" }), "282 Report other quiet");
  assert.equal(said({ kind: "explanatory", title: "Committee on Home Affairs, 248th Report on the Bill" }), "248 Report other quiet");
  assert.equal(said({ kind: "reference", title: "Comparison table of the old and new criminal laws", citation: { kind: "mapping_table" } }), "Table Old, new other quiet");
});
