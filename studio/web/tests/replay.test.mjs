import assert from "node:assert/strict";
import { test } from "node:test";
import { endOf, guessedBy, layers, letterOf, listed, missingIn, replay } from "../lib/replay.ts";

const item = (code, start, make, use, recipe, tree = true) => ({ code, tree, start, make, use, recipe });
const game = {
  id: "one", depth: 2, goal: 1, original: null, trained: null,
  items: [
    item("z1_gear", 0, 1, 0, { gives: 1, parts: [["z1_plate", 2], ["z4_ore", 1]] }),
    item("z1_plate", 0, 2, 2, { gives: 2, parts: [["z1_ore", 2]] }),
    item("z4_ore", 3, 0, 1, null), item("z1_ore", 9, 0, 2, null), item("raw_z9", 5, 0, 0, null, false),
  ],
};
const asks = (...items) => JSON.stringify({ tool: "get_info", arguments: { items } });
const makes = (name, count, ingredients) => JSON.stringify({ tool: "craft", arguments: { item: name, count, ingredients } });
const done = JSON.stringify({ tool: "finish", arguments: { message: "done" } });
const won = { won: true, end: "finished", turns: [
  [asks("z1_gear"), "z1_gear: you hold 0. Recipe: 2 z1_plate + 1 z4_ore -> 1 z1_gear", false],
  [asks("z1_plate"), "z1_plate: you hold 0. Recipe: 2 z1_ore -> 2 z1_plate", false],
  [makes("z1_plate", 2, { z1_ore: 2 }), "Successfully crafted 2 z1_plate", false],
  [makes("z1_gear", 1, { z1_plate: 2, z4_ore: 1 }), "Successfully crafted 1 z1_gear", false],
  [done, "done", false],
] };

test("a game won is told turn by turn, with what the model holds after each", () => {
  const frames = replay(game, won);
  assert.deepEqual(frames.map((frame) => frame.kind), ["start", "asks", "asks", "makes", "makes", "won"]);
  assert.equal(frames[1].call, "Asks how to make the goal.");
  assert.equal(frames[1].reply, "2 A + 1 B make 1 Goal.");
  assert.equal(frames[3].call, "Makes 2 A from 2 C.");
  assert.equal(frames[3].held.get("z1_ore"), 7);
  assert.equal(frames[2].held.get("z1_ore"), 9, "an earlier turn keeps what it held");
  assert.deepEqual(missingIn(game, frames[3]), [["z1_gear", 1]]);
  assert.deepEqual(missingIn(game, frames[5]), []);
  assert.equal(endOf(won), "Won");
});

test("each refusal of the game has its own words, and an unknown one is shown as it is", () => {
  const said = (reply) => replay(game, { won: false, end: "loop", turns: [[makes("z1_plate", 1, { z1_ore: 4 }), reply, true]] })[1].reply;
  assert.equal(said("Error: count 1 is not a multiple of the recipe's result, 2"), "Refused: A comes 2 at a time, not 1.");
  assert.equal(said("Error: missing required ingredient z4_ore"), "Refused: A also needs B.");
  assert.equal(said("Error: wrong amount of z1_ore. Need 2, provided 4"), "Refused: it takes 2 C, not 4.");
  assert.equal(said("Error: extra ingredients not required: z4_ore, raw_z9"), "Refused: A needs no B or D.");
  assert.equal(said("Error: not enough in the inventory: z1_ore: need 20, have 9, z4_ore: need 4, have 3"), "Refused: it holds 9 C and needs 20 and 3 B and needs 4.");
  assert.equal(said("Error: no recipe found for z4_ore"), "Refused: B can't be made.");
  assert.equal(said("Error: something new"), "Error: something new");
});

test("an item made without asking counts as guessed until the model asks for its recipe", () => {
  const frames = replay(game, { won: false, end: "turns", turns: [
    [makes("z1_plate", 1, {}), "Error: count 1 is not a multiple of the recipe's result, 2", true],
    [asks("z1_plate"), "z1_plate: you hold 0. Recipe: 2 z1_ore -> 2 z1_plate", false],
  ] });
  assert.deepEqual(guessedBy(frames, 1), ["z1_plate"]);
  assert.deepEqual(guessedBy(frames, 2), []);
  assert.equal(frames[1].call, "Tries to make 1 A from nothing.");
});

test("an answer that isn't a call, and a finish without the goal, are refused turns", () => {
  const frames = replay(game, { won: false, end: "finished", turns: [["I will craft it", "Error: not valid JSON", true], [done, "done", false]] });
  assert.equal(frames[1].reply, "Refused: not a tool call.");
  assert.equal(frames[2].reply, "Lost: the goal isn't made.");
  assert.equal(frames[2].kind, "refused");
  assert.equal(endOf({ won: false, end: "finished", turns: [] }), "Lost");
  assert.equal(endOf({ won: false, end: "loop", turns: [] }), "Stopped: it repeats itself");
});

test("the tree puts the goal first, the starting items last, and leaves out what the recipe doesn't use", () => {
  const { lines, ways } = layers(game);
  assert.deepEqual(lines[0].map((dot) => dot.code), ["z1_gear"]);
  assert.deepEqual(lines.at(-1).map((dot) => dot.code).sort(), ["z1_ore", "z4_ore"]);
  assert.ok(!lines.flat().some((dot) => dot.code === "raw_z9"));
  assert.ok(ways.some((way) => way.length === 3), "a way that skips a line bends there");
});

test("names follow the recipe, and go on after Z", () => {
  assert.deepEqual([0, 1, 26, 27, 53].map(letterOf), ["Goal", "A", "Z", "A2", "A3"]);
  assert.equal(listed(["A", "B", "C"]), "A, B and C");
});
