import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";
import { setTimeout as wait } from "node:timers/promises";

const REACT = `
export const useState = (first) => globalThis.hooks.state(first);
export const useRef = (current) => globalThis.hooks.state({ current })[0];
export const useCallback = (made) => made;
export const useEffect = (effect) => globalThis.hooks.effects.push(effect);`;
registerHooks({
  resolve: (name, from, next) => (name === "react" ? { url: "test:react", shortCircuit: true } : next(/^\.\.?\/[^.]+$/.test(name) ? `${name}.ts` : name, from)),
  load: (url, from, next) => (url === "test:react" ? { format: "module", source: REACT, shortCircuit: true } : next(url, from)),
});
const { useRun } = await import("../lib/use-run.ts");
const { moneyOf, priceTitle } = await import("../lib/format.ts");

const EVENTS = [{ seq: 1, type: "phase" }, { seq: 2, type: "metric" }];
/** The page as it is drawn after each change, on a studio that answers `events`. */
function opened(events) {
  const kept = [], drawn = [];
  let place = 0;
  globalThis.window = { setTimeout, clearTimeout, setInterval: () => 0, clearInterval: () => {}, dispatchEvent: () => {} };
  globalThis.EventSource = class { addEventListener() {} close() {} };
  globalThis.fetch = async (path) => (path.includes("/events") ? events() : { ok: true, json: async () => ({ id: "a" }) });
  const draw = () => { place = 0; hooks.effects = []; drawn.push(useRun("a")); };
  globalThis.hooks = {
    effects: [],
    state(first) {
      const at = place++;
      if (!(at in kept)) kept[at] = first;
      return [kept[at], (next) => { kept[at] = typeof next === "function" ? next(kept[at]) : next; draw(); }];
    },
  };
  draw();
  const close = hooks.effects[0]();
  return { drawn, close };
}

test("a run is loaded only once its past events are there, so nothing is said too early about them", async () => {
  const { drawn, close } = opened(async () => { await wait(20); return { ok: true, json: async () => ({ events: EVENTS, more: false }) }; });
  await wait(60);
  close();
  assert.ok(drawn.some((run) => run.pipeline && !run.loaded), "the run is drawn before its events");
  assert.ok(drawn.filter((run) => run.loaded).every((run) => run.events.length === 2), "never loaded without them");
  assert.equal(drawn.at(-1).loaded, true);
});

test("a run without any event is loaded too, and one that can't be read isn't", async () => {
  const none = opened(async () => ({ ok: true, json: async () => ({ events: [], more: false }) }));
  await wait(20);
  none.close();
  assert.equal(none.drawn.at(-1).loaded, true);
  const lost = opened(async () => { throw new Error("no answer"); });
  await wait(20);
  lost.close();
  assert.equal(lost.drawn.at(-1).loaded, false);
});

test("the amounts of a price are told while it waits, and only the limit once it was approved", () => {
  const plan = { worst_usd: 0.7, spent_usd: 0.73, budget_usd: 15 };
  assert.equal(moneyOf(plan, "waiting", false), "It stops by itself before $0.70. You have spent $0.73 of $15.");
  assert.equal(moneyOf(plan, "waiting", true), "It stops by itself before $0.70. You have spent $0.73 of $15, in simulated dollars.");
  assert.equal(moneyOf(plan, "done", false), "The limit you approved was $0.70.");
  assert.equal(moneyOf(plan, "stopped", false), "", "a run cancelled at its price approved nothing");
  assert.equal(moneyOf({ ...plan, worst_usd: 0 }, "done", false), "Nothing to pay.");
});

test("the price of a run says that its version was trained only once it was", () => {
  assert.equal(priceTitle("waiting", "todo", 1251, 80), "Ready to train on 1,251 examples and check on 80 others");
  for (const training of ["todo", "running"]) assert.equal(priceTitle("done", training, 251, 80), "Approved to train on 251 examples and check on 80 others");
  assert.equal(priceTitle("done", "done", 251, 80), "Trained on 251 examples, checked on 80 others");
  assert.equal(priceTitle("done", "done", 251, 0), "Trained on 251 examples");
  for (const early of ["stopped", "failed"]) {
    assert.equal(priceTitle("done", early, 251, 80), "The training on 251 examples did not finish");
    assert.equal(priceTitle(early, "todo", 251, 80), "This version was not trained: the run ended at its price");
  }
});
