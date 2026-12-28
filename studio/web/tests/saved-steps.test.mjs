import assert from "node:assert/strict";
import { test } from "node:test";
import { savedSteps } from "../lib/saved-steps.ts";

test("a step saved before any check is the last one and not the best", () => {
  assert.deepEqual(savedSteps([], { step: 17, bytes: 90, kept_bytes: 0 }), [{ step: 17, bytes: 90 }]);
});

test("the best step and the last one share the files on the disk", () => {
  const checks = [[40, 0.3], [80, 0.1], [120, 0.2]];
  assert.deepEqual(savedSteps(checks, { step: 131, bytes: 90, kept_bytes: 30 }), [{ step: 80, bytes: 30 }, { step: 131, bytes: 60 }]);
  assert.deepEqual(savedSteps(checks, { step: 80, bytes: 90, kept_bytes: 30 }), [{ step: 80, bytes: 90 }], "a check after the saved step doesn't count");
});
