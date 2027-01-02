import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { registerHooks } from "node:module";
import { test } from "node:test";

registerHooks({ resolve: (name, from, next) => next(/^\.\.?\/[^.]+$/.test(name) ? `${name}.ts` : name, from) });
const { colorAway, colorFor, drawn, isWaiting, landingAt, presentAt, spotsOf, threadOf } = await import("../lib/gather.ts");

const palette = {
  colors: ["blue", "straw", "brick", "cyan", "plum", "ochre", "cream", "lilac"],
  close_colors: [["brick", "ochre"], ["plum", "cream"], ["cyan", "cream"], ["brick", "lilac"], ["blue", "plum"], ["straw", "cyan"], ["cyan", "lilac"], ["straw", "ochre"]],
};
const agent = (name, place = 0, more = {}) => ({ id: name.toLowerCase(), name, animal: "hare", color: "blue", way: "words", place, here: true, ...more });
const [OTTO, MIRA, JUNO, PIP] = ["Otto", "Mira", "Juno", "Pip"].map((name, place) => agent(name, place));
const names = (spots) => spots.map((spot) => spot && `${spot.agent.name}${spot.soon && ` ${spot.soon}`}${spot.next ? ` then ${spot.next.agent.name}` : ""}`);

test("an agent keeps its color beside another animal that wears the same", () => {
  assert.equal(colorFor({ animal: "hare", color: "cyan" }, [{ animal: "hedgehog", color: "cyan" }], [], palette), "cyan");
});

test("beside its own animal it takes a color that nobody confuses, and leaves the one of somebody who left", () => {
  const close = (one, two) => one === two || palette.close_colors.some((pair) => pair.includes(one) && pair.includes(two));
  for (const worn of palette.colors) for (const own of palette.colors) assert.ok(!close(colorFor({ animal: "hare", color: own }, [{ animal: "hare", color: worn }], [], palette), worn));
  assert.notEqual(colorFor({ animal: "hare", color: "straw" }, [], [{ animal: "hare", color: "straw" }], palette), "straw");
});

test("those who aren't in the group keep their own colors, whoever joins, and one who comes in is never close to its own animal there", () => {
  const close = (one, two) => one === two || palette.close_colors.some((pair) => pair.includes(one) && pair.includes(two));
  const hares = palette.colors.map((color, at) => agent(`Hare${at}`, 0, { color }));
  const strip = (inside) => hares.filter((one) => !inside.some((other) => other.id === one.id)).map((one) => colorAway(one, inside));
  for (const first of hares) {
    const inside = [first];
    assert.deepEqual(strip(inside), hares.filter((one) => one !== first).map((one) => one.color), "nobody in the strip changes");
    assert.equal(new Set(strip(inside)).size, 7, "and no two of them look the same");
    for (const next of hares) if (next !== first) assert.ok(!close(colorFor(next, inside, [], palette), first.color), `${next.color} beside ${first.color}`);
  }
  assert.equal(colorAway(hares[0], [{ ...hares[0], color: "cream", here: false }]), "cream", "one who left keeps the color of its messages");
});

test("a dropped agent lands once the group is drawn with it, or once the answer is no", () => {
  const before = spotsOf([OTTO, MIRA], []);
  const joined = spotsOf([OTTO, MIRA], [{ number: 0, joins: { ...PIP, place: 2 }, leaves: null }]);
  assert.equal(drawn(before, 0), drawn(spotsOf([OTTO, MIRA], []), 0), "nothing lands while the answer is on its way");
  assert.notEqual(drawn(before, 0), drawn(joined, 0));
  assert.notEqual(drawn(before, 0), drawn(before, 1), "a refusal sends it back, with the same group");
});

test("the page never lands an agent by itself after it asked the studio", async () => {
  const page = await readFile(new URL("../components/agents.tsx", import.meta.url), "utf8");
  const change = page.slice(page.indexOf("const change = async"), page.indexOf("const putInTalk"));
  assert.ok(change.includes("setAnswers(") && !change.includes("land("), "the group isn't drawn yet at that moment");
});

test("in a swap the newcomer is drawn beside the one it replaces, and can be taken back by itself", async () => {
  const four = [OTTO, MIRA, JUNO, agent("Vivi", 3)];
  const spots = spotsOf(four, [{ number: 0, joins: PIP, leaves: "juno" }]);
  assert.deepEqual(spots.map((spot) => isWaiting(spot, "pip")), [false, false, true, false]);
  assert.ok(!isWaiting(spots[2], "juno") && !isWaiting(null, "pip") && !isWaiting(undefined, "pip"));
  assert.notEqual(drawn(spotsOf(four, []), 0), drawn(spots, 0));
  const meadow = await readFile(new URL("../components/meadow.tsx", import.meta.url), "utf8");
  assert.match(meadow, /<button type="button" className="next"[^>]*data-agent=\{still \? undefined : spot\.next\.agent\.id\}/, "a button, to click, to carry or to reach with the keyboard");
});

test("each stands where it was put, and a free place stays free", () => {
  assert.deepEqual(names(spotsOf([agent("Otto", 3), agent("Mira", 1)], [])), [null, "Mira", null, "Otto"]);
  assert.deepEqual(names(spotsOf([agent("Otto", 1), agent("Mira", 1)], [])), ["Mira", "Otto", null, null], "two never hide each other");
});

test("what is asked shows before it is made: who joins, who leaves, and who takes a place", () => {
  const here = [OTTO, MIRA, JUNO];
  assert.deepEqual(names(spotsOf(here, [{ number: 0, joins: PIP, leaves: null }])), ["Otto", "Mira", "Juno", "Pip joins"]);
  assert.deepEqual(names(spotsOf(here, [{ number: 0, joins: null, leaves: "mira" }])), ["Otto", "Mira leaves", "Juno", null]);
  assert.deepEqual(names(spotsOf(here, [{ number: 0, joins: { ...PIP, place: 1 }, leaves: "mira" }])), ["Otto", "Mira leaves then Pip", "Juno", null]);
  const [, mira] = spotsOf(here, [{ number: 0, joins: null, leaves: "mira" }, { number: 1, joins: { ...PIP, place: 1 }, leaves: null }]);
  assert.deepEqual([mira.number, mira.next.number], [0, 1], "each can still be taken back");
});

test("watched again, the group is the one of that moment", () => {
  const came = [{ before: 3, seat: 2, joined: true }, { before: 5, seat: 1, joined: false }, { before: 8, seat: 1, joined: true }];
  const at = (before) => presentAt([OTTO, MIRA, JUNO], came, before).map((one) => one.name).join(" ");
  assert.deepEqual([0, 2, 3, 5, 8].map(at), ["Otto Mira", "Otto Mira", "Otto Mira Juno", "Otto Juno", "Otto Mira Juno"]);
});

test("who joined and who left shows between the messages, never before the one above is whole", () => {
  const messages = [{ place: 0 }, { place: 1 }];
  const came = [{ before: 1, seat: 2, joined: true }, { before: 2, seat: 0, joined: false }];
  const order = (whole) => threadOf(messages, came, whole).map((line) => ("came" in line ? (line.came.joined ? "in" : "out") : line.message.place));
  assert.deepEqual(order(true), [0, "in", 1, "out"]);
  assert.deepEqual(order(false), [0, "in", 1]);
  assert.deepEqual(threadOf(messages.slice(0, 1), came, true).length, 2);
});

test("a carried agent lands on the nearest free place, or on somebody when four are there", () => {
  const middles = [100, 300, 500, 700];
  assert.equal(landingAt(310, middles, [false, true, false, true], false), 2);
  assert.equal(landingAt(290, middles, [true, true, true, true], false), 1);
  assert.equal(landingAt(290, middles, [true, true, false, false], true), 1, "one already in can change places");
});

const looks = await readFile("theme/looks.css", "utf8");
const both = (name, from = looks) => from.match(new RegExp(`${name}[^#]*light-dark\\((#\\w{6}), (#\\w{6})\\)`)).slice(1);
const light = (hex) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16) / 255).map((part) => (part <= 0.04045 ? part / 12.92 : ((part + 0.055) / 1.055) ** 2.4)).reduce((sum, part, at) => sum + part * [0.2126, 0.7152, 0.0722][at], 0);
const contrast = (one, two) => { const [low, high] = [light(one), light(two)].sort((a, b) => a - b); return (high + 0.05) / (low + 0.05); };

test("the painted part of an animal stands out from the page in both themes, whatever its color", async () => {
  const page = both("--surface:", await readFile("theme/tokens.css", "utf8"));
  for (const color of palette.colors) both(`data-color="${color}"`).forEach((own, at) => assert.ok(contrast(own, page[at]) >= 3, `${color} on ${page[at]}`));
});

test("an agent's color is for its ears, wings or spines: its body keeps the same calm color as Saphira's", () => {
  assert.equal(looks.match(/--paint-ink:/g).length, 1);
});

test("Saphira's small drawing is used up to 24 pixels, where the brushwork would hide the S of her tail", async () => {
  const source = await readFile("components/squirrel.tsx", "utf8");
  assert.match(source, /SMALL = 24;/);
  const [, small] = source.split("const ANIMALS")[0].split("\n").filter((line) => line.startsWith("  (id)"));
  assert.equal(small.match(/stroke="/g).length, 1, "one edge on one flat color");
});
