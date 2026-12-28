import assert from "node:assert/strict";
import test from "node:test";
import { canCut, fewerPasses, passesFor } from "../lib/passes.ts";
import { isOld } from "../lib/format.ts";

test("a training too long for this Mac tries 2 passes, and never a single one", () => {
  const cut = fewerPasses("small", 3, 3);
  assert.equal(passesFor("small", cut, 3), 2);
  assert.equal(canCut("small", cut), true);
  const last = fewerPasses("small", 2, 3);
  assert.equal(passesFor("small", last, 3), 3, "when 2 don't fit either, the usual passes come back");
  assert.equal(canCut("small", last), false, "and nothing is tried again");
});

test("another model or machine starts from the usual passes", () => {
  assert.equal(passesFor("large", fewerPasses("small", 3, 3), 3), 3);
  assert.equal(canCut("large", fewerPasses("small", 2, 3)), true);
});

test("a list says when it was read only once it is over a day old", () => {
  const now = Date.parse("2026-12-27T12:00:00Z");
  assert.equal(isOld("2026-12-26T13:00:00Z", now), false);
  assert.equal(isOld("2026-12-26T11:00:00Z", now), true);
});
