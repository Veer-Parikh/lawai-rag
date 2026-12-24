import assert from "node:assert/strict";
import { test } from "node:test";
import { isDate, longDate, today } from "./dates.ts";

test("a date is the same day in every time zone", () => {
  assert.equal(longDate("2024-07-01"), "1 July 2024");
  assert.equal(longDate("1862-01-01"), "1 January 1862");
  assert.equal(longDate(null), "");
  assert.equal(longDate("unknown"), "unknown");
});

test("today is the reader's day", () => {
  assert.equal(today(new Date(2026, 11, 3)), "2026-12-03");
  assert.equal(isDate("2024-07-01"), true);
  assert.equal(isDate("2024-13-01"), false);
  assert.equal(isDate("1 July"), false);
});
