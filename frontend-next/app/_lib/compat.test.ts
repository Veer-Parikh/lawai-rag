import assert from "node:assert/strict";
import { test } from "node:test";
import { anySignal, groupBy, randomId } from "./compat.ts";

test("groups keep the order in which their first items came", () => {
  assert.deepEqual([...groupBy(["b1", "a1", "b2"], (item) => item[0])], [["b", ["b1", "b2"]], ["a", ["a1"]]]);
  assert.equal(groupBy([], String).size, 0);
});

test("one of two signals is enough, whether it comes later or was there before", () => {
  const [first, second] = [new AbortController(), new AbortController()];
  const any = anySignal([first.signal, second.signal]);
  assert.equal(any.aborted, false);
  second.abort("stopped");
  first.abort("too late");
  assert.equal(any.reason, "stopped");
  assert.equal(anySignal([new AbortController().signal, first.signal]).reason, "too late");
});

test("a random ID has the form that the service accepts", () => {
  assert.match(randomId(), /^[0-9a-f]{32}$/);
  assert.notEqual(randomId(), randomId());
});
