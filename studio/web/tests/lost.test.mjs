import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { join } from "node:path";
import { test } from "node:test";

registerHooks({ resolve: (name, from, next) => next(/^\.\.?\/[^.]+$/.test(name) ? `${name}.ts` : name, from) });
const { gapOf, lossesOf, shortGap, verdictOf, withLoss } = await import("../lib/verdict.ts");
const { sameClock, sideBySide, signed } = await import("../lib/format.ts");

const LOST = { ids: ["gsm8k"], said: "lost points on arithmetic", fell: "Arithmetic fell from 78% to 64%." };
const versus = (gain, certain = true) => ({ gain, low: gain - 0.05, high: gain + 0.05, certain, detectable: 0.1 });
const side = { score: 0.65, seconds: 10 };

test("a gain on the test of the use case is never told without the real loss elsewhere", () => {
  const ahead = verdictOf("Version 19", { versus: versus(0.12) }, LOST, side, side, 150, "the best prompt");
  assert.equal(ahead.title, "Version 19 is 12 points ahead of the best prompt, but lost points on arithmetic");
  assert.match(ahead.detail, /^Arithmetic fell from 78% to 64%\. On its own test, /);
  assert.equal(ahead.text, "The true gap is likely between 7 and 17 points.");
  assert.match(shortGap(versus(0.12), LOST, "the best prompt"), /^Arithmetic fell from 78% to 64%\. 12 points ahead/);
  assert.match(withLoss("Version 19 is ahead of every other version", "Version 19", LOST, true), /, but lost points on arithmetic$/);
});

test("a loss is named too when the version is not ahead", () => {
  const tied = verdictOf("Version 19", { versus: versus(0.02, false) }, LOST, side, side, 150, "the best prompt");
  assert.equal(tied.title, "Version 19 and the best prompt are too close to call, and version 19 lost points on arithmetic");
});

test("nothing is added when nothing was surely lost", () => {
  assert.equal(withLoss("Version 3 is ahead", "Version 3", null, true), "Version 3 is ahead");
});

test("before another version, one line gives the best prompt and the last version, and never hides that they are close", async () => {
  const { soFar } = await import("../lib/verdict.ts");
  const told = (kind, share, more) => ({ kind, model: "m", tests: { main: { metrics: { success: share } } }, ...more });
  const version = (number, share, gain, certain) => told("trained", share, { label: `Version ${number}`, version: number, verdicts: { main: { best: "thinking", versus: versus(gain, certain), less_right: number === 2 ? "Version 2 learnt the format." : "" } } });
  const data = { main_test: "main", main_metric: "success", game: null, tests: [{ id: "main", name: "Dataset test", questions: 150 }], lines: [told("thinking", 0.93), version(2, 0.65, -0.28), version(1, 0.8, -0.13)] };
  const said = soFar(data, "m", "the best prompt");
  assert.equal(said.closed, "The best prompt gets 93%, version 2 gets 65%");
  assert.match(said.open, /^On the dataset test, 150 questions\. Version 2 is 28 points behind the best prompt\..*Version 2 learnt the format\.$/);
  assert.match(soFar({ ...data, lines: [data.lines[0], version(3, 0.91, -0.02, false)] }, "m", "the best prompt for LFM3").closed, /^The best prompt for LFM3 gets 93%, version 3 gets 91%, too close to call$/);
  assert.equal(soFar(data, "another", "the best prompt"), null);
  const played = { ...version(1, 0.5, 0.1), games: { played: true, said: "Version 1 wins 46 of 60 games, and the original won 5" } };
  assert.equal(soFar({ ...data, game: { id: "craft" }, lines: [data.lines[0], played] }, "m", "the best prompt").closed, "Version 1 wins 46 of 60 games, and the original won 5");
});

test("inside a sentence, the name of a dataset keeps its capitals and a common name loses its own", async () => {
  const { lower } = await import("../lib/format.ts");
  const shipped = readdirSync("../projects").filter((id) => existsSync(`../projects/${id}/project.toml`)).flatMap((id) => readFileSync(`../projects/${id}/project.toml`, "utf8").split("[[tests]]").slice(1).map((part) => /^name = "(.+)"$/m.exec(part)[1]));
  const imported = ["Dataset test", "Private test", "GSM8K"];
  const said = { "First test": "first test", "Harder test": "harder test", "Tool call test": "tool call test", "Renamed tables": "renamed tables", "Spider test": "Spider test", "MASSIVE test, in French": "MASSIVE test, in French", "Dataset test": "dataset test", "Private test": "private test", GSM8K: "GSM8K" };
  assert.deepEqual(Object.fromEntries([...shipped, ...imported].map((name) => [name, lower(name)])), said, "a new test must be added here, as a dataset or as a common name");
  assert.doesNotMatch(readFileSync("app/training/page.tsx", "utf8"), /toLowerCase/);
});

test("every version with a real loss is named, whatever its place on the test", () => {
  assert.equal(lossesOf([{ name: "Version 18", lost: null }, { name: "Version 19", lost: LOST }]), "Version 19: Arithmetic fell from 78% to 64%. ");
  for (const page of ["benchmark", "versions"]) assert.match(readFileSync(`components/${page}.tsx`, "utf8"), /lossesOf\(/);
});

test("the limit of a real gap never reads as zero", () => {
  const real = { gain: -0.0833, low: -0.162, high: -0.0025, certain: true, detectable: 0.1 };
  assert.deepEqual([signed(real.low), signed(real.high), signed(0.0042), signed(0), signed(-0.0004)], ["−16", "−0.3", "+0.4", "0", "−0.04"]);
  assert.match(gapOf("Version 3", "the best prompt", real), /8 points behind the best prompt\. The true gap is likely between 0\.3 and 16 points\.$/);
  assert.match(gapOf("Version 2", "the best prompt", { ...real, high: 0.0042, certain: false }), /between 16 points behind and 0\.4 points ahead\.$/);
  assert.match(gapOf("Version 4", "the best prompt", { ...real, gain: -0.004, low: -0.006, high: -0.002 }), /^Version 4 is 0\.4 points behind/);
});

test("a page that says a version is ahead also reads what it lost", () => {
  const GAIN = /\b(is|are) (really )?(\$\{\w+\} |ahead|better than)|\bahead of|\bbeats\b|scores highest|\.verdicts\b/;
  const pages = ["app", "components"].flatMap((folder) => readdirSync(folder, { recursive: true }).filter((name) => name.endsWith(".tsx")).map((name) => join(folder, name)));
  const telling = pages.filter((page) => GAIN.test(readFileSync(page, "utf8")));
  assert.ok(telling.length >= 3, "the pages that tell a gain were not found, so this test would prove nothing");
  assert.deepEqual(telling.filter((page) => !/\blost\b/.test(readFileSync(page, "utf8"))), []);
});

test("two scores and their gap always add up for the reader, with no more decimals than that takes", () => {
  const read = (...figures) => Object.values(sideBySide(...figures)).join(" ");
  assert.equal(read(0.855, 0.83, -0.025), "85.5% 83.0% −2.5");
  assert.equal(read(0.93, 0.65, -0.28), "93% 65% −28");
  assert.equal(read(0.7, 0.7, 0), "70% 70% 0");
  assert.equal(read(0.71, 0.712, 0.002), "71.0% 71.2% +0.2");
  for (let before = 0; before <= 800; before += 7) for (let after = 0; after <= 800; after += 11) {
    const shown = sideBySide(before / 800, after / 800, Number(((after - before) / 800).toFixed(4)));
    const [first, second, gap] = [shown.before, shown.after, shown.gap.replace("−", "-")].map((said) => Number.parseFloat(said));
    assert.ok(Math.abs(second - first - gap) < 0.0101, `${before} ${after}: ${JSON.stringify(shown)}`);
  }
});

test("a version is called faster only when both times were measured the same way", () => {
  const [slow, quick] = [{ score: 0.6, seconds: 300 }, { score: 0.65, seconds: 150 }];
  const said = (mine, best) => verdictOf("Version 2", { versus: versus(0.05) }, null, mine, best, 150, "the best prompt").detail;
  assert.match(said(quick, slow), /It answers in 1\.00 s instead of 2\.00 s\.$/);
  assert.match(said({ ...quick, about: true }, slow), /It answers in about 1\.00 s instead of 2\.00 s\.$/);
  assert.match(said({ ...quick, timed: "to the end" }, slow), /Their times were measured in two ways, so they aren't compared\.$/);
  assert.ok(sameClock({}, { timed: "" }), "a measure saved before this is a whole answer");
  assert.ok(!sameClock({ timed: "both" }, { timed: "both" }), "a job resumed the other way is comparable with nothing");
});
