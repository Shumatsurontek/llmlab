import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const source = (path) => readFile(new URL(`../${path}`, import.meta.url), "utf8");

test("the person always decides: a goal can be trained for, whatever its score says", async () => {
  const page = await source("components/goals.tsx");
  assert.match(page, /<Button disabled=\{off\} onClick=\{onTrain\}>/, "only a studio without its server stops the button");
});

test("a score that was not measured is said, never drawn", async () => {
  const page = await source("components/goals.tsx");
  assert.match(page, /<span className="quiet">Not measured<\/span>/);
  assert.match(page, /\{at !== undefined && <b style/, "no mark on the bar without a score");
});

test("a figure from elsewhere has its source and its number of questions beside it", async () => {
  const page = await source("components/goals.tsx");
  assert.match(page, /span\(\[low, high\], "%"\)\}<\/b> <a className="link" href=\{goal\.link\}/);
  assert.match(page, /On \{count\(goal\.published_questions\)\} questions, \{count\(goal\.questions\)\} here/);
});

test("the table follows the width of the page, which Saphira's panel makes smaller, and not the window", async () => {
  const style = await source("theme/goals.css");
  assert.match(style, /container: goals \/ inline-size/);
  assert.ok(!style.includes("@media"));
});

test("the start page knows the goals from the first answer of the server, so no line shows and then goes", async () => {
  const page = await source("components/starts.tsx");
  assert.match(page, /projects\.filter\(\(entry\) => entry\.is_goal\)/);
  assert.ok(!page.includes("/goals?model="), "a second request would come after the first drawing");
});

test("a use case that Claude can't write for never opens a run without examples", async () => {
  const [run, first] = await Promise.all([source("app/new/page.tsx"), source("components/first-examples.tsx")]);
  assert.match(run, /project\.starters > 0 && !project\.writable && .* === 0\) return .*<FirstExamples/);
  assert.match(first, /const write = claudeCanWrite\(project\) && <ButtonLink/, "the way to Claude is hidden where it writes nothing");
});
