import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { ACTS_COVERED, COURTS, fieldsOf, isNarrowed, keepFor, limitsOf, PLAIN, scopeWords, toFilters, without, yearProblem } from "./filters.ts";

const ask = (extra: Partial<Parameters<typeof toFilters>[0]> = {}) => ({ question: "bail", ...PLAIN, ...extra });

test("a plain question is searched everywhere, without a filter", () => {
  assert.deepEqual(toFilters(ask()), {});
  assert.equal(scopeWords(ask()), "");
  assert.equal(isNarrowed({}), false);
});

test("each choice becomes the filter of the service", () => {
  assert.deepEqual(toFilters(ask({ scope: "acts", asOf: "2020-01-01", narrow: { acts: ["IPC", "it-act-2000"] } })), {
    tiers: ["t0", "t1"], act_codes: ["IPC", "it-act-2000"], as_of: "2020-01-01",
  });
  assert.deepEqual(toFilters(ask({ scope: "judgments", narrow: { court: "delhi", from: 2023, to: 2024, cites: { code: "IPC", section: "498A" } } })), {
    tiers: ["t3", "t4"], courts: ["High Court of Delhi"], year_from: 2023, year_to: 2024, cited_sections: ["act:IPC:s498A"],
  });
  assert.deepEqual(toFilters(ask({ scope: "reports", narrow: { subject: "family" } })), { tiers: ["t2"], domains: ["family"] });
});

test("a filter that a source does not have is never sent: it would empty the result without a word", () => {
  const all = { acts: ["IPC"], court: "supreme", subject: "tax", from: 2000, to: 2010, cites: { code: "IPC", section: "302" } } as const;
  const narrow = { ...all, acts: [...all.acts] };
  assert.deepEqual(toFilters(ask({ scope: "all", narrow })), {});
  assert.deepEqual(toFilters(ask({ scope: "acts", narrow })), { tiers: ["t0", "t1"], act_codes: ["IPC"] });
  assert.deepEqual(keepFor("all", narrow), {});
  assert.deepEqual(keepFor("acts", narrow), { acts: ["IPC"] });
  assert.deepEqual(keepFor("reports", narrow), { subject: "tax" }); // most reports have no year in the index
  assert.deepEqual(fieldsOf("all"), []);
});

test("every limit has words, and can be taken away alone", () => {
  const words = (narrow: Parameters<typeof limitsOf>[0]) => limitsOf(narrow).map(({ label }) => label);
  assert.deepEqual(words({ court: "delhi", from: 2010, to: 2020, cites: { code: "IEA", section: "65B" } }), ["Delhi High Court", "2010 to 2020", "citing Evidence Act 65B"]);
  assert.deepEqual(words({ from: 2015, to: 2015 }), ["2015"]);
  assert.deepEqual(words({ from: 2015 }), ["from 2015"]);
  assert.deepEqual(words({ to: 2015 }), ["up to 2015"]);
  assert.deepEqual(words({ acts: ["IPC", "IEA"] }), ["IPC", "Evidence Act"]);
  assert.deepEqual(words({ subject: "banking_finance" }), ["Banking and finance"]);

  const narrow = { acts: ["IPC", "BNS"], from: 2010, to: 2020 };
  assert.deepEqual(without(narrow, "act:IPC"), { acts: ["BNS"], from: 2010, to: 2020 });
  assert.deepEqual(without(narrow, "years"), { acts: ["IPC", "BNS"] });
  assert.deepEqual(without({ acts: ["IPC"] }, "act:IPC"), {});
});

test("the question says where it was searched", () => {
  assert.equal(scopeWords(ask({ scope: "judgments", narrow: { court: "supreme", from: 2010 } })), "Only judgments, Supreme Court, from 2010");
  assert.equal(scopeWords(ask({ scope: "acts", asOf: "2020-01-01", narrow: { acts: ["IPC"] } })), "Only the Acts, IPC, law as on 1 January 2020");
  assert.equal(scopeWords(ask({ asOf: "2020-01-01" })), "Law as on 1 January 2020");
});

test("years that cannot be meant are named before anything is searched", () => {
  assert.equal(yearProblem("", "", 2026), "");
  assert.equal(yearProblem("2010", "2020", 2026), "");
  assert.match(yearProblem("20", "", 2026), /between 1950 and 2026/);
  assert.match(yearProblem("", "2027", 2026), /between 1950 and 2026/);
  assert.match(yearProblem("2020", "2010", 2026), /first year is after the last/);
});

test("the Acts and courts are spelled as the index spells them", () => {
  const manifest = readFileSync(new URL("../../../src/bharat_law/sources/manifests/t1_central_acts.yaml", import.meta.url), "utf8");
  for (const { code } of ACTS_COVERED.filter(({ code }) => /-\d{4}$/.test(code))) assert.match(manifest, new RegExp(`slug: ${code}\\b`), code);
  assert.equal(new Set(ACTS_COVERED.map(({ code }) => code)).size, ACTS_COVERED.length);
  assert.deepEqual(Object.values(COURTS).map(({ name }) => name), ["Supreme Court of India", "High Court of Delhi"]);
});
