import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

registerHooks({ resolve: (name, from, next) => next(/^\.\.?\/[^.]+$/.test(name) ? `${name}.ts` : name, from) });
const { answeredAt, flatterySaid, gapSaid, headlineOf, homeOf, isDrafting, isShared, moneyOf, priceIsReady, progressOf, reasonsOf, verdictSaid } = await import("../lib/side.ts");

const METHODS = ["lora", "dora", "qlora"];
const run = (place, over = {}) => ({
  id: METHODS[place], version: 20 + place, method: METHODS[place], status: "running", at: "train", training: true, error: "", step: 40, total: 100, kept_step: null,
  checks: [[10, 1.2]], phase: "", progress: {}, seconds_left: 120, seconds: 0, usd: 0.05, most_usd: 0.92, lost: null, ...over,
});
const three = (...over) => METHODS.map((_, place) => run(place, over[place]));
const failed = { status: "failed", training: false, most_usd: 0.05 }, stopped = { status: "stopped", training: false, most_usd: 0.05 };
const trained = { training: false, at: "export", kept_step: 80, most_usd: 0.05 };
const asking = { status: "waiting", at: "price", training: false, seconds_left: null, most_usd: 0.05, approved_usd: 0 };
const versus = (gain, low, high, certain) => ({ gain, low, high, certain });
const group = (verdict, runs = three(trained, trained, trained)) => [{ runs }, verdict];

test("the first seconds, before any curve, have their own sentence", () => {
  const starting = { step: 0, checks: [], seconds_left: null, usd: 0 };
  assert.equal(headlineOf(three(starting, starting, starting)), "Three machines are starting.");
  assert.equal(moneyOf(three(starting, starting, starting), false), "The curves start with the first check. $0.00 so far, $2.76 at most.");
  assert.equal(headlineOf(three({ checks: [] }, { checks: [] }, { checks: [] })), "Too early to tell.");
});

test("the title names each version that failed or stopped, and those that go on", () => {
  assert.equal(headlineOf(three()), "All three are learning.");
  assert.equal(headlineOf(three(failed)), "LoRA failed. The other two go on.");
  assert.equal(headlineOf(three(failed, {}, stopped)), "LoRA failed, QLoRA is stopped. DoRA goes on.");
  assert.equal(headlineOf(three(trained)), "LoRA has finished. DoRA and QLoRA go on.");
  assert.equal(headlineOf(three(trained, trained, trained)), "All three are trained.");
});

test("a version that waits for its new price is not said to go on, nor to be trained", () => {
  assert.equal(headlineOf(three(asking, failed, failed)), "LoRA waits for its new price.");
  assert.equal(moneyOf(three(asking, failed, failed), false), "$0.15 spent in all.");
  assert.equal(headlineOf(three(asking, asking, stopped)), "LoRA and DoRA wait for their new price.");
  assert.equal(headlineOf(three(asking, trained, trained)), "LoRA waits for its new price.");
  assert.equal(headlineOf(three(asking)), "LoRA waits for its new price. The other two go on.");
  assert.equal(headlineOf(three(asking, failed)), "DoRA failed, LoRA waits for its new price. QLoRA goes on.");
});

test("a reason that several share is said once", () => {
  const ended = (error) => ({ ...failed, error });
  assert.deepEqual(reasonsOf(three(ended("No card."), ended("No card."), ended("No card."))), ["No card."]);
  assert.deepEqual(reasonsOf(three(ended("No card."), ended("No room."), ended("No card."))), ["LoRA and QLoRA: No card.", "DoRA: No room."]);
  assert.deepEqual(reasonsOf(three(ended("No card."), trained, trained)), ["LoRA: No card."]);
});

test("an answer of step 0 is one from before the training, also while it runs", () => {
  assert.deepEqual([answeredAt(run(0), 0), answeredAt(run(0, failed), 0), answeredAt(run(0, failed), 40), answeredAt(run(0), 40)], ["before training", "before training", "step 40", ""]);
});

test("when all fail, the page says so with what was spent", () => {
  assert.equal(headlineOf(three(failed, failed, failed)), "All three failed.");
  assert.equal(moneyOf(three(failed, failed, failed), false), "$0.15 spent in all.");
  assert.equal(verdictSaid(...group({ kind: "none", pick: null, gaps: {} }, three(failed, failed, failed))).text, "$0.15 was spent in all. Your examples are kept.");
});

test("a version that is over can't spend more", () => {
  assert.equal(moneyOf(three(failed), false), "About 2 min left on Modal. $0.15 so far, $1.89 at most.");
});

test("each row says where its version is", () => {
  assert.equal(progressOf(run(0)), "Step 40 of 100");
  assert.equal(progressOf(run(0, { step: 0, phase: "Loading the model" })), "Loading the model");
  assert.equal(progressOf(run(0, failed)), "Failed, step 40");
  assert.equal(progressOf(run(0, { ...failed, step: 0 })), "Failed at the start");
  assert.equal(progressOf(run(0, trained)), "Step 80 kept");
  assert.equal(progressOf(run(0, asking)), "Waits for its new price");
  assert.equal(homeOf(run(0, trained), false), "Waiting for its turn");
  assert.equal(homeOf(run(0, { ...trained, phase: "Paused until the Mac charges" }), true), "Paused until the Mac charges");
});

test("no verdict says that a method is better than another", () => {
  const gaps = { lora: { dora: versus(-0.03, -0.09, 0.04, false) }, dora: { lora: versus(0.03, -0.04, 0.09, false) } };
  const close = verdictSaid(...group({ kind: "close", close: true, cheapest: true, reason: "cheapest", pick: "lora", best: "dora", rival: "lora", gaps }));
  assert.deepEqual(close, { title: "Too close to tell. Keep version 20, the cheapest", text: "Version 21 (DoRA) scored 3 points higher than version 20 (LoRA), which could be chance: the true gap is likely between 4 points behind and 9 points ahead." });
  const clear = verdictSaid(...group({ kind: "keep", close: false, pick: "dora", best: "dora", rival: "lora", gaps: { dora: { lora: versus(0.12, 0.05, 0.19, true) } } }));
  assert.deepEqual(clear, { title: "Keep version 21, trained with DoRA", text: "It is 12 points ahead of version 20 (LoRA). The true gap is likely between 5 and 19 points." });
  for (const said of [close, clear]) assert.doesNotMatch(`${said.title} ${said.text}`, /better/);
});

test("the reason of a choice that is too close is the one that the server gave", () => {
  const gaps = { lora: { dora: versus(-0.03, -0.09, 0.04, false) }, dora: { lora: versus(0.03, -0.04, 0.09, false) } };
  const title = (over) => verdictSaid(...group({ kind: "close", close: true, cheapest: false, best: "dora", rival: "lora", gaps, ...over })).title;
  assert.equal(title({ pick: "dora", reason: "higher" }), "Too close to tell. Keep version 21, the best score at the same price");
  assert.equal(title({ pick: "lora", reason: "higher" }), "Too close to tell. Keep version 20, the best score at the lowest price");
  assert.equal(title({ pick: "lora", reason: "equal" }), "Too close to tell. Keep version 20, at the same score and price");
  assert.equal(title({ pick: "lora", reason: "sound" }), "Too close to tell. Keep version 20, with no sure loss elsewhere");
});

test("the best one that lost another ability is said before its score", () => {
  const runs = three(trained, { ...trained, lost: { said: "lost points on arithmetic", fell: "Arithmetic fell from 78% to 64%." } }, trained);
  const said = verdictSaid(...group({ kind: "lost", close: false, pick: "dora", best: "dora", rival: "lora", gaps: { dora: { lora: versus(0.12, 0.05, 0.19, true) } } }, runs));
  assert.equal(said.title, "Version 21 (DoRA) scores highest, but it lost points on arithmetic");
  assert.match(said.text, /^Arithmetic fell from 78% to 64%\. On your messages, it is 12 points ahead/);
});

test("a gap that could be chance says it, and a small flattery has no number", () => {
  assert.equal(gapSaid(versus(-0.09, -0.15, -0.03, true)), "9 points behind");
  assert.equal(gapSaid(versus(0.03, -0.04, 0.09, false)), "3 points ahead, or chance");
  assert.equal(flatterySaid({ flattery: 0.021 }, 3), "Picking the best of three flatters its score, here by up to about 2 points.");
  assert.equal(flatterySaid({ flattery: 0.004 }, 2), "Picking the best of two flatters its score.");
});

test("a price can be opened only once it is made", () => {
  assert.equal(priceIsReady(run(0, asking)), true);
  assert.equal(priceIsReady(run(0, { ...asking, status: "running" })), false, "it waits behind the others");
  assert.equal(priceIsReady(run(0)), false);
});

test("between players side by side nobody is picked, and the losses are named", () => {
  const gaps = { lora: { dora: versus(0.03, -0.05, 0.1, false) }, dora: { lora: versus(-0.03, -0.1, 0.05, false) } };
  const lost = { ids: ["arc-easy"], said: "lost points on general questions", fell: "General questions fell from 74% to 60%." };
  const told = { kind: "close", close: true, games_decide: true, pick: null, best: "lora", rival: "dora", gaps };
  const { title, text } = verdictSaid(...group(told, three(trained, { ...trained, lost }, failed)));
  assert.equal(title, "Too close to tell");
  assert.equal(text, "Version 20 (LoRA) is 3 points ahead of version 21 (DoRA) on the next call, which could be chance. Version 21: General questions fell from 74% to 60%. Whole games decide, and the version that you keep plays them.");
  const sure = { ...told, kind: "keep", close: false, gaps: { ...gaps, lora: { dora: versus(0.2, 0.1, 0.3, true) } } };
  assert.equal(verdictSaid(...group(sure, three(trained, trained, failed))).title, "These versions haven't played whole games yet", "a sure gap on the next call picks nobody either");
});

test("in an empty studio, Settings, Saphira and Agents name a use case only once the person opened one", () => {
  const nothing = { empty: true, picked: false };
  for (const page of ["/settings/", "/saphira/", "/agents/"]) {
    assert.equal(isDrafting(page, nothing), true, page);
    assert.equal(isDrafting(page, { empty: true, picked: true }), false, `${page} once an example is open`);
    assert.equal(isDrafting(page, { empty: false, picked: false }), false, `${page} once the studio holds a run`);
    assert.equal(isShared(page), true, "the agents stay in reach from the short sidebar");
  }
  assert.equal(isDrafting("/", { empty: true, picked: true }), true, "the home of an empty studio is the ways to begin");
  assert.equal(isDrafting("/data/", nothing), false);
  assert.equal(isDrafting("/start/", { empty: false, picked: true }), true);
});
