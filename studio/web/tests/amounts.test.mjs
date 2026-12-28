import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

registerHooks({ resolve: (name, from, next) => next(/^\.\.?\/[^.]+$/.test(name) ? `${name}.ts` : name, from) });
const { byAmount, opening } = await import("../lib/format.ts");
const names = (amounts) => byAmount(amounts).map(([name]) => name);

test("recipe depths follow their number, whatever their amounts", () => {
  assert.deepEqual(names({ "Recipe depth 3": 90, "Recipe depth 1": 40, "Recipe depth 10": 1, "Recipe depth 2": 50 }), ["Recipe depth 1", "Recipe depth 2", "Recipe depth 3", "Recipe depth 10"]);
});
test("other types go from the largest to the smallest", () => {
  assert.deepEqual(names({ chat: 3, facts: 9, "Level 2": 5 }), ["facts", "Level 2", "chat"]);
});
test("a long message is offered by its first whole words, a short one as it is", () => {
  assert.equal(opening("What is 17 + 25?"), "What is 17 + 25?");
  assert.equal(opening("A shop owner purchases three types of items for his store. He buys 150 notebooks."), "A shop owner purchases three types of items for his store…");
  assert.equal(opening("Two\n lines"), "Two lines");
  assert.equal(opening("x".repeat(80)), `${"x".repeat(60)}…`, "one long word is still cut");
});
