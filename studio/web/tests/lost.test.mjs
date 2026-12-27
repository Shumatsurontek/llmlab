import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { registerHooks } from "node:module";
import { join } from "node:path";
import { test } from "node:test";

registerHooks({ resolve: (name, from, next) => next(/^\.\.?\/[^.]+$/.test(name) ? `${name}.ts` : name, from) });
const { gapOf, lossesOf, shortGap, verdictOf, withLoss } = await import("../lib/verdict.ts");
const { signed } = await import("../lib/format.ts");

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
