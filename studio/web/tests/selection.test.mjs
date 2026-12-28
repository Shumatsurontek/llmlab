import assert from "node:assert/strict";
import test from "node:test";
import { alone, hasChoices, hillsOf, keptNow, leftOut, mixed, notTold, ticked, withAsked } from "../lib/selection.ts";

const value = (name, rows, examples, kept = true) => ({ name, rows, examples, kept });
const domains = (kept = true) => ({ name: "domain", judges: false, sure: false, values: [value("maths", 100, 90), value("code", 80, 40, kept)] });
const passed = { name: "passed", judges: true, sure: true, values: [value("no", 60, 50, false), value("yes", 40, 38)] };
const selection = (more) => ({ columns: [], thoughts: null, limits: [{ tokens: 1024, examples: 10 }, { tokens: 2048, examples: 10 }], asks: "", tokens: 2048, left_out: [], ...more });

test("a small dataset with two columns has nothing to choose, so its page doesn't change", () => {
  assert.equal(hasChoices(selection({})), false);
  assert.equal(hasChoices(selection({ columns: [domains()] })), true);
  assert.equal(hasChoices(selection({ limits: [{ tokens: 1024, examples: 9 }, { tokens: 2048, examples: 10 }] })), true);
});

test("the selection asked again is the one shown, and a column kept whole isn't in it", () => {
  assert.deepEqual(keptNow(selection({ columns: [domains()] })).keep, {});
  assert.deepEqual(keptNow(selection({ columns: [domains(false), passed] })).keep, { domain: ["maths"], passed: ["yes"] });
});

test("a value is left out, then taken back, and a column that judges the rows always says what it keeps", () => {
  const now = { keep: {}, tokens: 2048, thoughts: false };
  const without = ticked(now, domains(), "code", false);
  assert.deepEqual(without.keep, { domain: ["maths"] });
  assert.deepEqual(ticked(without, domains(), "code", true).keep, {});
  assert.deepEqual(ticked({ ...now, keep: { passed: ["yes"] } }, passed, "no", true).keep, { passed: ["no", "yes"] });
  assert.deepEqual(ticked(without, domains(), "maths", false).keep, { domain: [] }, "nothing ticked keeps nothing");
});

test("each reason is told once with its count, and one row is not many", () => {
  const out = [{ why: "domain", kind: "yours", rows: 3 }, { why: "model", kind: "yours", rows: 4 }, { why: "It is too long", kind: "long", rows: 1200 }, { why: "It repeats another one", kind: "repeated", rows: 1 }];
  assert.equal(leftOut({ left_out: out, tokens: 2048 }), "1,200 are longer than 2,048 tokens, 1 repeats another row and you left out 7");
  assert.equal(leftOut({ left_out: [], tokens: 2048 }), "");
});

test("one value can be kept alone in a click, and the other choices stay", () => {
  assert.deepEqual(alone({ keep: { domain: ["code"], passed: ["yes"] }, tokens: 1024, thoughts: false }, domains(), "maths"), { keep: { domain: ["maths"], passed: ["yes"] }, tokens: 1024, thoughts: false });
});

test("a value that isn't ticked has no hill, whatever ticking it would bring", () => {
  assert.deepEqual(hillsOf(domains(false)).map(({ now }) => now), [90, 0]);
});

test("the rows shown take turns between the values", () => {
  const row = (id, domain) => ({ id, values: { domain } });
  const rows = [row(1, "a"), row(2, "a"), row(3, "a"), row(4, "b"), row(5, "b")];
  assert.deepEqual(mixed(rows, "domain").map(({ id }) => id), [1, 4, 2, 5, 3]);
  assert.deepEqual(mixed(rows, "").map(({ id }) => id), [1, 2, 3, 4, 5]);
});

test("the rows too long are counted under the title, and not a second time", () => {
  assert.deepEqual(notTold(["1 row in 2 is too long", "3 rows are too long", "1 message in 9 has a blank to fill"]), ["1 message in 9 has a blank to fill"]);
});

test("a choice shows at once, before its counts", () => {
  const shown = withAsked(selection({ columns: [domains(), passed], asks: "reward" }), { keep: { domain: ["code"], passed: ["yes"], reward: ["1"] }, tokens: 1024, thoughts: false });
  assert.deepEqual(shown.columns.map((column) => column.values.map((entry) => entry.kept)), [[false, true], [false, true]]);
  assert.deepEqual([shown.tokens, shown.asks], [1024, ""]);
});
