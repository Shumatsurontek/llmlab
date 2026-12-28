import assert from "node:assert/strict";
import { test } from "node:test";
import { ticksOf, topOf } from "../lib/scale.ts";

const curve = (studied, checks) => ({ steps: [], studied, checks });

test("the scale follows the unseen examples once there is a check", () => {
  assert.equal(topOf([curve([[1, 3.2]], [])]).toFixed(2), "5.12");
  assert.equal(topOf([curve([[1, 3.2], [10, 0.4], [20, 0.3]], [[20, 0.25]])]).toFixed(2), "0.40");
  assert.equal(topOf([curve([[1, 3.2], [10, 0.9], [20, 0.8]], [[20, 0.7]])]).toFixed(2), "1.12");
});

test("an error that falls fast before the first check still shows its fall", () => {
  const real = curve([[1, 0.74], [10, 0.41], [20, 0.06], [40, 0.021]], [[40, 0.0126]]);
  assert.equal(topOf([real]), 0.06, "on 27 December 2026 the drawing was empty: everything was above 0.02");
});

test("small errors get their own ticks, and never only a zero", () => {
  assert.deepEqual(ticksOf(0.06), ["0", "0.02", "0.04", "0.06"]);
  assert.deepEqual(ticksOf(1), ["0", "0.2", "0.4", "0.6", "0.8", "1.0"]);
  assert.deepEqual(ticksOf(1.2), ["0", "0.25", "0.50", "0.75", "1.00"]);
  assert.deepEqual(ticksOf(5), ["0", "1", "2", "3", "4", "5"]);
  for (let top = 0.006; top < 8; top *= 1.13) assert.ok(ticksOf(top).length >= 2 && ticksOf(top).length <= 10, `${top}: ${ticksOf(top)}`);
});
