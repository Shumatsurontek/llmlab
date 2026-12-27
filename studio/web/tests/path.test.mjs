import assert from "node:assert/strict";
import { test } from "node:test";
import { leftToWin, partToOpen, promptText, warningOf } from "../lib/path.ts";

const parts = [{ name: "de" }, { name: "fr" }];

test("the measure says what is left to win, and never what a training will do", () => {
  assert.equal(leftToWin("room", false), "At least ten points are left to win.");
  assert.equal(leftToWin("unclear", false), "There may be ten points left to win, or fewer.");
  assert.equal(leftToWin("little", false), "Fewer than ten points are left to win: you can stop here and use it.");
  assert.equal(leftToWin("little", true), "Fewer than ten points are left to win: you can stop here.");
});

test("a copied prompt holds its instruction and its examples, in order", () => {
  assert.equal(promptText({ system: "One label only.", examples: [["bonjour", "general"], ["il pleut ?", "weather"]] }), "One label only.\n\nMessage: bonjour\nAnswer: general\n\nMessage: il pleut ?\nAnswer: weather");
  assert.equal(promptText({ system: "One label only.", examples: [] }), "One label only.");
});

test("several languages wait for a choice, and anything else opens on its first part", () => {
  assert.equal(partToOpen(parts, "51 languages"), "");
  assert.equal(partToOpen(parts, "French and German"), "");
  assert.equal(partToOpen(parts, "English"), "de");
  assert.equal(partToOpen(parts, ""), "de");
  assert.equal(partToOpen([{ name: "default" }], "51 languages"), "default");
});

test("the list of datasets only warns", () => {
  assert.equal(warningOf({ gated: false, licence: { care: false, short: "Commercial use" } }), "");
  assert.equal(warningOf({ gated: false, licence: { care: true, short: "Not commercial" } }), "Not commercial");
  assert.equal(warningOf({ gated: false, licence: { care: true, short: "No licence" } }), "No licence");
  assert.equal(warningOf({ gated: true, licence: { care: true, short: "No licence" } }), "Asks for terms");
});
