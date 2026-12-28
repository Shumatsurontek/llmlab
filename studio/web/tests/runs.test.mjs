import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

registerHooks({ resolve: (name, from, next) => next(/^\.\.?\/[^.]+$/.test(name) ? `${name}.ts` : name, from) });
const { firstRun, rowsOf, waitsForChoice } = await import("../lib/runs.ts");
const { asideHref, chosenEarlier, firstOf, chosenOnTest, isScoring, leftSaid, mostUntested } = await import("../lib/setups.ts");
const { nowOf, versionOf } = await import("../lib/now.ts");

const run = (id, more = {}) => ({ id, project: "emoji", writer: "claude", status: "done", at: null, held_by: "", loop: 1, model: "m", method: "lora", score: null, group: null, version: null, created_at: "", ...more });
const line = (version, pipeline_id, score, loop = 1) => ({ kind: "trained", version, pipeline_id, loop, label: `Version ${version}`, tests: score === undefined ? {} : { t: { metrics: { m: score } } } });
const dataOf = (...lines) => ({ main_test: "t", main_metric: "m", lines });
const rows = (runs, data) => rowsOf(runs, data, (one) => versionOf(data, one));
const three = (...more) => ["lora", "dora", "qlora"].map((method, index) => run(method, { method, group: "g", version: 5 + index, ...more[index] }));

test("a run is named after the versions it made, and its score belongs to one of them", () => {
  const [row] = rows([run("a", { loop: 2, score: 0.71, version: 18 })], dataOf(line(5, "a", 0.54), line(18, "a", 0.71, 2)));
  assert.deepEqual([row.name, row.scored, row.made.version, row.state], ["Versions 5 and 18", 18, 18, "done"]);
});

test("a run that stopped before its version has no invented number", () => {
  for (const status of ["stopped", "failed"]) assert.equal(rows([run("a", { status, at: "price" })], dataOf(line(4, "b", 0.6)))[0].name, "No version");
});

test("a comparison is one row, with every method and the version kept", () => {
  const data = dataOf(line(5, "lora"), line(6, "dora", 0.8), line(7, "qlora"));
  const found = rows([...three({}, { score: 0.8 }).toReversed(), run("old", { score: 0.5, version: 1 })], data);
  assert.equal(found.length, 2);
  assert.deepEqual([found[0].id, found[0].name, found[0].note, found[0].score, found[0].methods, found[0].made.version], ["dora", "Versions 5, 6 and 7", "version 6 kept", 0.8, ["lora", "dora", "qlora"], 6]);
});

test("a failure in a comparison is said without hiding the others", () => {
  const [row] = rows(three({}, { status: "failed", at: "train" }), dataOf(line(5, "lora"), line(7, "qlora")));
  assert.deepEqual([row.note, row.state], ["1 failed", "choose"]);
  assert.equal(rows(three(...Array(3).fill({ status: "failed" })), dataOf())[0].state, "failed");
});

test("a choice waits only when all is scored, none is kept and two are left", () => {
  assert.equal(waitsForChoice(three()), true);
  assert.equal(waitsForChoice(three({ status: "running" })), false);
  assert.equal(waitsForChoice(three({ score: 0.8 })), false);
  assert.equal(waitsForChoice(three({ status: "failed" }, { status: "stopped" })), false);
  assert.equal(waitsForChoice([run("a")]), false);
});

test("the first page speaks of the whole comparison, never of the one that failed or was not kept", () => {
  const studio = (runs) => ({ pipelines: runs, models: [], projects: [] });
  const say = (runs) => nowOf(firstRun(runs), studio(runs), dataOf());
  assert.equal(say(three({ status: "failed" })).title, "Two versions wait for your choice");
  assert.equal(say(three(...Array(3).fill({ status: "running", at: "train" }))).title, "Versions 5, 6 and 7 are training");
  assert.equal(say(three({ status: "failed" }, { score: 0.8 })).title, "Nothing waits for you");
  assert.equal(firstRun(three({}, {}, { score: 0.8 })).id, "qlora");
  assert.equal(firstRun([]), undefined);
});

test("a run that waits behind other work never says that Claude is writing", () => {
  const studio = { pipelines: [], models: [], projects: [] };
  const held = nowOf(run("a", { status: "running", at: "write", held_by: "The prompts are being measured first" }), studio, dataOf());
  assert.deepEqual([held.title, held.text], ["Your run waits for its turn", "The prompts are being measured first. It then starts by itself."]);
  assert.equal(nowOf(run("a", { status: "running", at: "write" }), studio, dataOf()).title, "Claude is writing examples");
});

test("what is in progress comes first", () => {
  assert.deepEqual(rows([run("a", { score: 1 }), run("b", { status: "waiting", at: "price" })], dataOf()).map((row) => row.id), ["b", "a"]);
});

const setUp = (kind, model, score) => ({ kind, model, label: `${kind} ${model}`, tests: score === undefined ? {} : { t: {} } });
test("the highest set-up is never among the others, whoever has it", () => {
  const [top, own, prompt, best, bare, other, waiting, person] = [setUp("thinking", "big", 0.8), setUp("trained", "small", 0.65), setUp("examples", "other", 0.6), setUp("examples", "small", 0.5), setUp("original", "small", 0.01), setUp("original", "big", 0.01), setUp("trained", "small"), setUp("reference", "", 0.98)];
  const lines = [top, own, prompt, best, bare, other, waiting, person];
  assert.deepEqual(firstOf(lines, "t", best, own), [top, own, best, bare, waiting, person]);
  assert.deepEqual(firstOf(lines, "t", best, prompt, own), [top, own, prompt, best, bare, waiting, person]);
  const older = setUp("trained", "small", 0.7);
  assert.deepEqual(firstOf([top, older, own, best, bare, person], "t", best, own, own), [top, own, best, bare, person], "the other versions are compared in their own view");
});

test("the versions kept from the tests are compared on the data set that holds the most of them", () => {
  const made = (version, data_version, state) => ({ ...line(version, `r${version}`), data_version, state });
  const lines = [made(19, 4, "scored"), made(18, 3, "scored"), made(17, 3, "scored aside"), made(9, 2, "scored aside"), made(8, 2, "scored aside")];
  assert.equal(asideHref(mostUntested(lines)), "/benchmark/?view=versions&on=aside&data=2", "not the newest set, whose only version has seen the tests");
  assert.equal(mostUntested([made(9, 2, "scored aside"), made(17, 3, "scored aside")]), 3, "with as many in two sets, the newest");
  assert.equal(asideHref(mostUntested([made(19, 4, "scored")])), "/benchmark/?view=versions&on=aside");
});

test("a run of a player shows the games won, never its score on the next call", () => {
  const played = (won) => ({ games: { played: true, won, of: 60, score: won / 60 } });
  const data = { ...dataOf({ ...line(1, "a", 0.98), ...played(36) }, { ...line(2, "b", 0.99), games: { played: false } }), game: { id: "crafting", games: 60 } };
  const found = rows([run("a", { score: 0.98, version: 1 }), run("b", { score: 0.99, version: 2 })], data);
  assert.deepEqual(found.map((row) => row.said), ["36 of 60", ""]);
});

test("the search of the best prompt says where it is, and never that a test chose", () => {
  const told = { reason: "", phase: "", way: "", left: ["Forced emoji", "Thinking"], ways: 5, time: { least: 120, most: 300 }, stage: "aside", messages: 156, chosen_on: "", cannot: "" };
  const tried = "3 of 5 prompts tried on 156 messages kept aside.";
  assert.equal(leftSaid({ ...told, status: "running", way: "Forced emoji" }), `${tried} Now “forced emoji”, 2 to 5 min left in all.`);
  assert.match(leftSaid({ ...told, status: "waiting" }), /What you start goes first\.$/);
  assert.equal(leftSaid({ ...told, status: "stopped", reason: "You stopped it." }), `You stopped it. ${tried} Only the best one then meets the test.`);
  assert.equal(leftSaid({ ...told, status: "stopped", cannot: "This needs 20 messages." }), "This needs 20 messages.");
  const last = { ...told, stage: "test", left: ["Thinking"], ways: 1, time: { least: 300, most: 300 } };
  assert.equal(leftSaid({ ...last, status: "running", way: "Thinking" }), "The best prompt is chosen. “Thinking” now meets the test, about 5 min left.");
  assert.match(leftSaid({ ...last, status: "stopped", reason: "You stopped it." }), /not scored on the test yet\.$/);
  assert.deepEqual(["waiting", "running", "stopped", "done"].map((status) => isScoring({ ...told, status })), [true, true, false, false]);
  assert.deepEqual(["test", "aside", ""].map((chosen_on) => chosenOnTest({ ...told, status: "done", chosen_on })), [true, false, false]);
});

test("a prompt above the best one is explained only when the best was chosen before the test", () => {
  const before = { chosen_on: "aside", messages: 155 };
  assert.equal(chosenEarlier(0.93, [0.57, 0.96], before), "The best prompt was chosen before this test, on 155 messages kept aside, so another prompt can score higher here.");
  assert.equal(chosenEarlier(0.96, [0.57, 0.96], before), "", "an equal score contradicts nothing");
  assert.equal(chosenEarlier(0.93, [0.96], { chosen_on: "test" }), "", "chosen on the test itself, the best is the highest");
  assert.equal(chosenEarlier(undefined, [0.96], before), "");
  assert.equal(chosenEarlier(0.93, [0.96], undefined), "");
});
