import assert from "node:assert/strict";
import { test } from "node:test";
import { amountsOf, endOf, leftOf, rowsOf, stoppedEarly } from "../lib/mistakes.ts";

const side = (version, won, calls) => ({ version, won, calls, score: won / 300, low: 0, high: 1 });
const gap = { gain: 0.2, low: 0.1, high: 0.3, certain: true };
const meaning = { tone: "good", word: "Real gain", more: "" };
const told = {
  said: "", games: 300, gap, meaning, sides: { before: side(1, 180, 15.74), after: side(2, 240, 16) }, depths: [{ depth: 3, games: 150, before: 95, after: 130 }],
  outside: [{ id: "gsm8k", name: "Arithmetic", questions: 200, gap, meaning, before: side(1, 0, 0), after: side(2, 0, 0) }], unmeasured: [],
};

test("the games decide, and each skill outside them is compared with the version it goes on from", () => {
  const [games, sums] = rowsOf(told);
  assert.deepEqual([games.decides, games.questions, games.against], [true, 300, "version 1"]);
  assert.deepEqual([sums.name, sums.decides, sums.questions], ["Arithmetic", false, 200]);
});

test("the calls of a game are an average, and the games of each depth are counted", () => {
  assert.deepEqual(amountsOf(told).map((one) => one.sides), [["15.7", "16.0"], ["95 of 150", "130 of 150"]]);
});

const played = (games, seconds) => Array.from({ length: games + 1 }, (_, index) => ({ at: new Date(index * seconds * 1000).toISOString(), payload: { done: index, total: 560 } }));
test("the time left follows the pace of the latest games, and is not told too early", () => {
  assert.equal(leftOf([]), null);
  assert.equal(leftOf(played(5, 2)), null);
  assert.equal(leftOf(played(60, 2)), 1000);
  const slept = [...played(60, 2), ...played(60, 2).slice(1).map((one, index) => ({ at: new Date(9e6 + index * 2000).toISOString(), payload: { done: 61 + index, total: 560 } }))];
  assert.equal(leftOf(slept), 880, "a night between two games doesn't count once it is far behind");
});

const run = (statuses, status = "done") => ({ status, config: { mistakes: { version: 1 } }, steps: Object.entries(statuses).map(([name, status]) => ({ name, status })) });
test("a run that stopped before its training opens on the reason, and a finished one on its comparison", () => {
  const stopped = run({ write: "done", check: "done", approve: "skipped", train: "skipped", compare: "skipped" });
  const finished = run({ write: "done", check: "done", approve: "done", train: "done", compare: "done", propose: "skipped" });
  assert.deepEqual([endOf(stopped).name, stoppedEarly(stopped)], ["check", true]);
  assert.deepEqual([endOf(finished).name, stoppedEarly(finished)], ["compare", false]);
  assert.equal(stoppedEarly({ ...stopped, config: {} }), false, "a usual run never has this end");
});
