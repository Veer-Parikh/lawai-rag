import assert from "node:assert/strict";
import { test } from "node:test";
import type { Authority } from "./evidence.ts";
import { ACTS_COVERED } from "./filters.ts";
import { plateOf } from "./plate.ts";

const source = (patch: object) => ({ number: 1, kind: "statute", from: "", section: "", title: "", label: "", reference: "", ref: null, citation: null, item: null, status: null, ...patch }) as unknown as Authority;
const said = (patch: object) => { const { big, small, domain, withdrawn, quiet } = plateOf(source(patch)); return [big, small, domain, withdrawn && "withdrawn", quiet && "quiet"].filter(Boolean).join(" "); };

test("the name of every Act that is covered fits on a plate", () => {
  for (const { code, short } of ACTS_COVERED) assert.ok(short.length <= 7, `${code}: ${short}`);
});

test("a source is called what a lawyer calls it", () => {
  assert.equal(said({ ref: { code: "BNS", section: "103" }, item: { status: "in_force" } }), "103 BNS offences");
  assert.equal(said({ ref: { code: "IEA", section: "65B" }, status: "repealed" }), "65B IEA evidence withdrawn");
  assert.equal(said({ from: "POCSO ACT 2012", section: "6", item: { status: "consolidated_text" } }), "6 POCSO other");
  assert.equal(said({ from: "Information Technology Act, 2000", section: "66D", item: { status: "consolidated_text", anchor: "act:it-act-2000:s66D" } }), "66D IT Act other");
  assert.equal(said({ from: "Constitution of India", section: "21", citation: { kind: "statute", anchor: "act:COI:a21" } }), "21 Const. other");
  assert.equal(said({ kind: "judgment", from: "Supreme Court of India, 14 June 2011", citation: { kind: "judgment", issued_on: "2011-06-14" } }), "2011 SC other");
  assert.equal(said({ kind: "judgment", from: "Delhi High Court", reference: "[2024] 1 HCR (DEL) 5" }), "2024 High Ct other");
  assert.equal(said({ kind: "explanatory", title: "Law Commission of India, Report No. 282: Amendment in Section 154" }), "282 Report other quiet");
  assert.equal(said({ kind: "explanatory", title: "Committee on Home Affairs, 248th Report on the Bill" }), "248 Report other quiet");
  assert.equal(said({ kind: "reference", title: "Notification S.O. 850(E), 23 February 2024", citation: { kind: "notification", issued_on: "2024-02-23" } }), "2024 Gazette other");
  assert.equal(said({ kind: "reference", title: "NI ACT 1881 s. 138", citation: { kind: "statute", anchor: "act:ni-act-1881:s138" } }), "138 NI Act other");
  assert.equal(said({ kind: "reference", title: "COI art. 21", citation: { kind: "statute", anchor: "act:COI:a21" } }), "21 Const. other");
  assert.equal(said({ kind: "reference", title: "Comparison table of the old and new criminal laws", citation: { kind: "mapping_table" } }), "Table Old, new other quiet");
});
