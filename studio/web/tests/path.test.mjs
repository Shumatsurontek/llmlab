import assert from "node:assert/strict";
import { test } from "node:test";
import { leftToWin, isAbout, promptText, together } from "../lib/path.ts";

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

test("a checked dataset comes first only when it shares a subject with the search", () => {
  const bitext = "Customer support bitext/Bitext-customer-support-llm-chatbot-training-dataset";
  assert.equal(isAbout(bitext, ["sort", "my", "customers", "emails"]), true);
  assert.equal(isAbout(bitext, ["trier", "mes", "emails", "customer support"]), true);
  assert.equal(isAbout(bitext, ["sort", "bird", "songs"]), false);
});

test("identical copies make one row, the one without a warning first, then the most downloaded", () => {
  const entry = (by, same, downloads, warned = false) => ({ by, same, downloads, warned });
  const shown = together([entry("copy", "a", 135), entry("other", "b", 9), entry("author", "a", 15819), entry("warned", "a", 99999, true), entry("bare", "", 1), entry("bare too", "", 1)]);
  assert.deepEqual(shown.map(({ first, copies }) => [first.by, ...copies.map((copy) => copy.by)]), [["author", "copy", "warned"], ["other"], ["bare"], ["bare too"]]);
});
