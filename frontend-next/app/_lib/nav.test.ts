import assert from "node:assert/strict";
import { test } from "node:test";
import { ADMIN, internalPath, isCurrent, MAIN } from "./nav.ts";

test("after signing in, only pages of this site are opened", () => {
  assert.equal(internalPath("/codes?act=IPC&section=302#row"), "/codes?act=IPC&section=302#row");
  assert.equal(internalPath("/matters/1"), "/matters/1");
  for (const elsewhere of ["//evil.example", "/\\evil.example", "/\t/evil.example", "https://evil.example", "javascript:alert(1)", "/.//evil.example", "matters", "", null, undefined]) {
    assert.equal(internalPath(elsewhere), null, String(elsewhere));
  }
  assert.equal(internalPath("/login?next=/login"), null);
});

test("a page marks its entry in the navigation, and the pages that belong to it too", () => {
  const current = (pathname: string, items = MAIN) => items.filter((item) => isCurrent(pathname, item)).map(({ label }) => label);
  assert.deepEqual(current("/law/IPC/302"), ["Codes"]);
  assert.deepEqual(current("/judgment/sc:2024_1_114_139"), ["Ask"]);
  assert.deepEqual(current("/matters/1"), ["Matters"]);
  assert.deepEqual(current("/mattersof"), []);
  assert.deepEqual(current("/"), []);
  assert.deepEqual(current("/admin/sources", ADMIN), ["Sources"]);
  assert.deepEqual(current("/admin", ADMIN), ["Overview"]);
});
