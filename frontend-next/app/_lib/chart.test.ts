import assert from "node:assert/strict";
import { test } from "node:test";
import { moveOn, nearestTo, placeOn, ticksOf } from "./chart.ts";

test("a value stands at its share of the axis", () => {
  const axis = { min: 75, max: 100, step: 5 };
  assert.deepEqual([75, 95, 100].map((value) => placeOn(axis, value)), [0, 80, 100]);
  assert.deepEqual(ticksOf(axis), [75, 80, 85, 90, 95, 100]);
  // Steps such as 0.1 add up to 0.30000000000000004.
  assert.deepEqual(ticksOf({ min: 0, max: 0.3, step: 0.1 }), [0, 0.1, 0.2, 0.3]);
});

const lines = [[{ x: 10, y: 20 }, { x: 40, y: 80 }, { x: 60, y: 90 }], [{ x: 12, y: 50 }, { x: 90, y: 95 }]];

test("the nearest point is the one that looks nearest, whatever the shape of the drawing", () => {
  // 20 to the side is far on a wide drawing, 30 up or down is not.
  assert.deepEqual(nearestTo(lines, { x: 32, y: 50 }, { width: 1000, height: 200 }), [0, 1]);
  assert.deepEqual(nearestTo(lines, { x: 32, y: 50 }, { width: 200, height: 1000 }), [1, 0]);
});

test("the arrow keys go along a line, and to the line above or below", () => {
  assert.deepEqual(moveOn(lines, [0, 0], "ArrowRight"), [0, 1]);
  assert.deepEqual(moveOn(lines, [0, 2], "ArrowRight"), [0, 2]);
  assert.deepEqual(moveOn(lines, [0, 0], "ArrowLeft"), [0, 0]);
  assert.deepEqual(moveOn(lines, [0, 2], "ArrowDown"), [1, 1]);
  assert.deepEqual(moveOn(lines, [1, 0], "ArrowUp"), [0, 0]);
  assert.deepEqual(moveOn(lines, [1, 0], "ArrowDown"), [1, 0]);
  assert.deepEqual([moveOn(lines, [0, 1], "Home"), moveOn(lines, [0, 1], "End")], [[0, 0], [0, 2]]);
  assert.equal(moveOn(lines, [0, 1], "Tab"), null);
});
