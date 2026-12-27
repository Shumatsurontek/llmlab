import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { heightOf, isBlue, isOneKind } from "../lib/by-type.ts";

const source = (path) => readFile(new URL(`../${path}`, import.meta.url), "utf8");

test("a type is blue or green by its name alone, and the names of the studio give both", () => {
  const names = ["Facts", "Choices", "Negations", "Nuances", "Slang", "Order", "Can't be known", "Conversations", "Insists on words", "Sums"];
  assert.deepEqual(names.map(isBlue), names.toReversed().map(isBlue).toReversed());
  const blue = names.filter(isBlue).length;
  assert.ok(blue >= 3 && blue <= 7, `${blue} blue of ${names.length}`);
});

test("every landscape gives its names, so none falls back on the order of the counts", async () => {
  assert.match(await source("components/landscape.tsx"), /<Hills values=\{values\} names=\{types\.map/);
  assert.match(await source("lib/hills.ts"), /blue \? blue\[place\]! : rank % 2/);
});

test("no painting for one type, for nearly all in one, or for nothing to count", () => {
  assert.ok(isOneKind([]) && isOneKind([12]) && isOneKind([96, 4]) && isOneKind([0, 0, 0]));
  assert.ok(!isOneKind([95, 5]) && !isOneKind([10, 7, 0]));
});

test("the pages and the import draw the line of one type at the same place", async () => {
  const limit = (text) => text.match(/MOSTLY_ONE = ([\d.]+)/)[1];
  assert.equal(limit(await source("lib/by-type.ts")), limit(await source("../server/src/studio/bring/teach.py")));
});

test("Answers and Data show their types by the same component, and count what the reader looks for", async () => {
  const [answers, data] = [await source("app/evaluate/page.tsx"), await source("app/data/page.tsx")];
  assert.match(answers, /<ByType types=\{kinds\.map\(\(entry\) => \(\{ name: entry\.name, count: entry\.wrong, all: entry\.all \}\)\)\} of="wrong"/);
  assert.match(data, /<ByType types=\{kinds\}/);
  assert.ok(![answers, data].some((page) => /<Kinds|<Split/.test(page)));
});

test("on Answers a hill is the share of wrong answers, so 7 of 14 stands twice as tall as 7 of 28, and on Data it is the count", () => {
  assert.deepEqual([{ count: 7, all: 14 }, { count: 7, all: 28 }, { count: 0, all: 9 }, { count: 0, all: 0 }, { count: 254 }].map(heightOf), [50, 25, 0, 0, 254]);
});

test("each page says in words what makes a hill tall, and the picture and the bars both use it", async () => {
  assert.match(await source("app/evaluate/page.tsx"), /height="share of wrong answers"/);
  assert.match(await source("app/data/page.tsx"), /height=\{`number of /);
  const landscape = await source("components/landscape.tsx");
  assert.match(landscape, /const values = types\.map\(heightOf\);/);
  assert.match(landscape, /"--part": heightOf\(type\) \/ most/);
});

test("the list of runs waits for the names of the versions, or for the reason they can't be read", async () => {
  const page = await source("app/training/page.tsx");
  const waits = page.indexOf('if (!data && !unread) return <Page title="Training"><Loading />');
  assert.ok(waits > 0 && waits < page.indexOf("rowsOf("));
});

test("only short answers share the narrow columns of Benchmark, which would cut the name of a tool", async () => {
  assert.match(await source("components/benchmark.tsx"), /look=\{useful\.short \? "against" : undefined\}/);
});

test("a page with nothing to show stays still: only the empty plane of the activations breathes", async () => {
  const style = await source("theme/activations.css");
  assert.ok(style.includes("g.empty { animation: breathe") && !/[^g]\.empty \{ animation/.test(style));
});
