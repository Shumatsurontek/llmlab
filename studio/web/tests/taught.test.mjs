import assert from "node:assert/strict";
import { test } from "node:test";
import { firstTaught } from "../lib/format.ts";

const history = [
  { role: "user", content: "Make a door" },
  { role: "assistant", content: "look up door" },
  { role: "tool", content: "a door needs 6 planks" },
  { role: "assistant", content: "make a door" },
];
const last = { history, speaker: "tool", message: "made 1 door", answer: "done" };

test("an example that teaches one answer shows its last message and that answer", () => {
  assert.deepEqual(firstTaught({ ...last, learned: [] }), { before: history, message: "made 1 door", by: "tool", first: "done" });
});

test("an example that teaches several shows the first one, after the message it follows", () => {
  assert.deepEqual(firstTaught({ ...last, learned: [1, 3] }), { before: [], message: "Make a door", by: undefined, first: "look up door" });
});

test("a first answer that follows a tool's result says so", () => {
  assert.deepEqual(firstTaught({ ...last, learned: [3] }), { before: history.slice(0, 2), message: "a door needs 6 planks", by: "tool", first: "make a door" });
});
