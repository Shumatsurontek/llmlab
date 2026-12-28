import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

registerHooks({ resolve: (name, from, next) => next(/^\.\.?\/[^.]+$/.test(name) ? `${name}.ts` : name, from) });
const { againSaid, alreadySaid, cutsOf, filledSaid, leftSaid, orderSaid, speedSaid, testSaid, timeSaid, untrainedSaid } = await import("../lib/worth.ts");

const line = (name, score, low, high, seconds) => ({ name, label: name, score, low, high, seconds });
const sums = { messages: 200, best: "thinking", lines: [line("original", 0, 0, 0.02, 84.3), line("prompt", 0.71, 0.644, 0.768, 102.5), line("examples", 0.705, 0.638, 0.764, 98.1), line("thinking", 0.885, 0.833, 0.922, 243)] };
const labels = { messages: 200, best: "prompt", lines: [line("prompt", 0.4, 0.33, 0.47, 7)] };
const dataset = (least_to_show) => ({ name: "Dataset test", questions: 150, least_to_show });

test("the price says what the best prompt already does, where it was measured, and what is left", () => {
  assert.equal(alreadySaid(sums), "The best prompt already gets 89% right (83% to 92%) on 200 messages kept aside. About 11 points are left to win.");
  assert.match(alreadySaid({ ...sums, best: "original", lines: [line("original", 1, 0.98, 1, 5)] }), /^The original with no prompt already gets 100% right .* Nothing is left to win\.$/);
});

test("a model never timed on these messages gets a wide range, and a measured one gets one figure", () => {
  assert.equal(timeSaid({ least: 250, most: 3010, measured: false }, "LFM3 1.7B"), "Between 4 and 50 min: LFM3 1.7B was never timed on these messages. The time gets exact while it runs.");
  assert.equal(timeSaid({ least: 1240, most: 1240, measured: true }, "LFM3 1.7B"), "About 21 min, like the last one.");
  assert.equal(timeSaid({ least: 40, most: 130, measured: false }, "LFM3 1.7B").split(":")[0], "Between 40 s and 2 min");
  assert.equal(timeSaid({ least: 180, most: 17040, measured: false }, "LFM3 1.7B").split(":")[0], "Between 3 min and 5 h");
});

test("the test that judges is named apart, with the score a version needs there", () => {
  assert.equal(testSaid(sums, dataset(0.98)), "Dataset test, 150 other questions, judges the version. To show a real gain there, a version has to reach about 98%, 9 points more.");
  assert.match(testSaid(sums, dataset(null)), /Even a perfect version might not show a real gain there\.$/);
  assert.equal(testSaid(sums, null), "", "whole games are judged another way");
});

test("speed is a reason to train only when the best prompt thinks and is slower for it", () => {
  assert.equal(speedSaid(sums), "Speed can be a reason to train: this prompt thinks first and takes 243 s for 200 answers, against 103 s for the best one without thinking (71%). The same score without thinking would be a gain.");
  assert.equal(speedSaid(labels), "");
  assert.equal(speedSaid({ ...sums, lines: sums.lines.map((one) => ({ ...one, seconds: 100 })) }), "");
});

test("the time left comes from the answers already written, never from a promise", () => {
  assert.equal(leftSaid({ status: "running", time_left: { least: 380, most: 380 } }), "about 6 min left");
  assert.equal(leftSaid({ status: "running", time_left: { least: 300, most: 1500 } }), "5 to 25 min left", "the prompts to come were never timed");
  assert.equal(leftSaid({ status: "running", time_left: null }), "its time left shows after the first answers");
  assert.equal(leftSaid({ status: "waiting", time_left: null }), "it waits for this Mac");
});

test("a dataset that a benchmark uses says what a model already gets on it", () => {
  assert.equal(untrainedSaid([]), "");
  assert.equal(untrainedSaid([{ benchmark: "Arithmetic", model: "Qwen3 1.7B", score: 0.78, low: 0.718, high: 0.832 }]), "Without training, Qwen3 1.7B already gets 78% right (72% to 83%) on Arithmetic, the benchmark here that comes from this dataset.");
});

const cut = (count) => ({ count, said: `${count} answers were cut at 512 pieces of text and count as wrong` });
const scored = (share, seconds, length, held = null, stopped = held?.count ?? 0) => ({ traces: { metrics: { success: share }, seconds, length, cut: held, stopped } });
const versus = (gain, certain = true) => ({ gain, certain });
function studied({ versions = [{ version: 1, share: 0.653, gain: -0.28 }], ...more } = {}) {
  const prompts = [["original", 0, 68.5, 849, cut(22)], ["grammar", 0.393, 128.8, 1517, cut(91)], ["prompt", 0.707, 79.5, 1034, cut(42)], ["examples", 0.76, 69.9, 772, cut(33)], ["thinking", 0.933, 200, 476, null, 3]].map(([kind, share, seconds, length, held, stopped]) => ({ kind, label: kind, model: "m", tests: scored(share, seconds, length, held, stopped), verdicts: {}, so_far: {} }));
  const own = versions.map(({ version, share, gain, certain }) => ({ kind: "trained", label: `Version ${version}`, version, model: "m", data_version: version, tests: scored(share, 36.7, 405, null, 1), so_far: {}, verdicts: { traces: { best: "thinking", fast: "examples", versus: versus(gain, certain), least_to_show: 0.99 } } }));
  return { answer_tokens: 512, main_test: "traces", main_metric: "success", game: null, tests: [{ id: "traces", name: "Dataset test", questions: 150 }], lines: [...prompts, ...own], ...more };
}

test("before another version, the price says what the first one got, and what could change it", () => {
  const [first, speed, change, enough] = againSaid(studied(), "m", 1);
  assert.equal(first, "On the dataset test, version 1 gets 65% right and the best prompt 93%, on the same 150 questions. That gap is real. To show a real gain, a version has to reach about 99%.");
  assert.equal(speed, "What training gave is speed: 37 s for 150 answers, against 200 s.");
  assert.equal(change, "What could change the result: another part of the data, since this run has the same examples, or examples with longer answers (version 1 writes about 410 characters, the best prompt without thinking 770). Nobody measured that here yet.");
  assert.equal(enough, "If the best prompt is enough for you, it needs no training.");
});

test("a score that only a perfect version could reach is said in answers, not as 100%", () => {
  const data = studied();
  data.lines.at(-1).verdicts.traces.least_to_show = 1;
  assert.match(againSaid(data, "m", 1)[0], /a version has to get all 150 right\.$/);
});

test("a run with other examples isn't told that it has the same ones, and the best version speaks", () => {
  const said = againSaid(studied({ versions: [{ version: 1, share: 0.7, gain: -0.2 }, { version: 2, share: 0.6, gain: -0.3 }] }), "m", 3);
  assert.match(said[0], /your best version, version 1, gets 70%/);
  assert.match(said.join(" "), /What could change the result: the new examples, or/);
});

test("a version ahead of the best prompt isn't told that the prompt is enough, and games say nothing here", () => {
  const ahead = againSaid(studied({ versions: [{ version: 1, share: 0.99, gain: 0.06 }] }), "m", 1).join(" ");
  assert.doesNotMatch(ahead, /enough|could change|has to reach/);
  assert.match(againSaid(studied({ versions: [{ version: 1, share: 0.9, gain: -0.03, certain: false }] }), "m", 1)[0], /That gap could be chance\./);
  assert.deepEqual(againSaid(studied({ game: "craft" }), "m", 1), []);
  assert.deepEqual(againSaid(studied(), "another", 1), []);
});

test("the cut answers are named for the prompts that the text compares, and only for those", () => {
  const lines = sums.lines.map((one) => ({ ...one, cut: one.name === "thinking" ? null : cut(57) }));
  assert.equal(cutsOf({ ...sums, lines }), "prompt: 57 answers were cut at 512 pieces of text and count as wrong.");
  assert.equal(cutsOf(sums), "");
});

test("the order of prompts is only doubted where answers were cut, and never to excuse a version that was cut too", () => {
  const data = studied();
  const [best, lead] = data.lines.slice(-2);
  lead.tests.traces.cut = cut(20);
  assert.doesNotMatch(orderSaid(data, "traces", lead, best), /doesn't come from this/);
  for (const line of data.lines) line.tests.traces.cut = null;
  assert.equal(orderSaid(data, "traces", lead, best), "");
  data.lines[2].tests.traces.cut = cut(42);
  assert.match(orderSaid(data, "traces", lead, best), /^“prompt” may score higher than shown: 42 of its 150 answers were cut at 512/);
});

test("while other prompts wait for their score, the price names only what is measured", () => {
  const data = studied();
  const lead = data.lines.at(-1);
  Object.assign(lead, { verdicts: {}, so_far: { traces: "Too close" } });
  assert.equal(againSaid(data, "m", 1)[0], "On the dataset test, version 1 gets 65% right and the plain prompt 71%. The other prompts aren't all scored yet: one of them may already be enough.");
});

test("a forced format that ended the answers is said beside the score, and only then", () => {
  const lines = [{ label: "Plain prompt", filled: null }, { label: "Forced format", filled: 197 }, { label: "Examples, forced format", filled: 147 }];
  assert.equal(filledSaid(lines, 200), "“Forced format” and “Examples, forced format” may score higher than shown: 197 and 147 of their 200 answers ran on to the end of the forced format.");
  assert.equal(filledSaid(lines.slice(0, 2), 200), "“Forced format” may score higher than shown: 197 of its 200 answers ran on to the end of the forced format.");
  assert.equal(filledSaid(lines.slice(0, 1), 200), "");
});
