import assert from "node:assert/strict";
import test from "node:test";
import { cheapest, untriedFor } from "../lib/cards.ts";
import { tooLongSaid, untriedSaid } from "../lib/format.ts";

const guess = (gpu, method, usd, more = {}) => ({ gpu, method, expected_usd: usd, worst_usd: 2 * usd, expected_seconds: 600 * usd, fits: true, lacks_memory: "", ...more });
const tried = (gpu) => gpu === "L4";
const CARDS = [guess("mac", "lora", 0, { fits: false }), guess("L4", "lora", 1, { fits: false }), guess("H100", "lora", 9), guess("A10", "lora", 3), guess("T4", "lora", 2, { lacks_memory: "too small" })];

test("the cheapest card that nobody tried is offered, when it has the memory and the time", () => {
  assert.deepEqual(untriedFor(CARDS, ["lora"], tried), { gpu: "A10", expected_usd: 3, worst_usd: 6, expected_seconds: 1800 });
  assert.equal(untriedFor(CARDS.filter((one) => one.gpu !== "A10" && one.gpu !== "H100"), ["lora"], tried), undefined);
  assert.equal(cheapest([]), undefined);
});

test("several versions need one card that can train them all, and pay for each", () => {
  const both = [...CARDS, guess("L4", "dora", 2), guess("A10", "dora", 4, { fits: false }), guess("H100", "dora", 11), guess("T4", "dora", 1), guess("mac", "dora", 0)];
  assert.deepEqual(untriedFor(both, ["lora", "dora"], tried), { gpu: "H100", expected_usd: 20, worst_usd: 40, expected_seconds: 6600 });
});

test("a training too long says the way out that exists", () => {
  const long = { expected_seconds: 7200 }, card = guess("A10", "lora", 3), offer = { ...card, name: "A10" };
  assert.match(tooLongSaid(true, long, card, undefined), /^This needs about 120 min, and this Mac trains for 90 min at most\. On Modal, it takes about 30 min and costs about \$3\.00\.$/);
  for (const here of [true, false]) {
    const said = tooLongSaid(here, long, undefined, offer);
    assert.ok(said.endsWith(untriedSaid("A10", card)) && !said.includes("fewer passes"));
    assert.match(said, /about \$3\.00 and at most \$6\.00\. It is not tried here yet/);
  }
  assert.match(tooLongSaid(true, long, undefined, undefined), /Use fewer passes or fewer examples\.$/);
  assert.match(tooLongSaid(false, long, undefined, undefined), /Use fewer passes or a longer limit\.$/);
});
