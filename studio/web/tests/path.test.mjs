import assert from "node:assert/strict";
import { test } from "node:test";
import { rowsOf, since } from "../lib/format.ts";
import { isAbout, promptText, together } from "../lib/path.ts";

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
  const entry = (by, same, downloads) => ({ by, same, downloads });
  const shown = together([entry("copy", "a", 135), entry("other", "b", 9), entry("author", "a", 15819), entry("bare", "", 1), entry("bare too", "", 1)]);
  assert.deepEqual(shown.map(({ first, copies }) => [first.by, ...copies.map((copy) => copy.by)]), [["author", "copy"], ["other"], ["bare"], ["bare too"]]);
});

test("a size is exact until a million rows", () => {
  assert.deepEqual([1, 10051, 16915816, 25886364489].map(rowsOf), ["1 row", "10,051 rows", "16.9 million rows", "25.9 billion rows"]);
});

test("the age of a list is said in one unit", () => {
  const now = Date.parse("2026-12-27T16:00:00Z");
  assert.deepEqual(["2026-12-27T15:30:00Z", "2026-12-27T14:59:00Z", "2026-12-27T04:00:00Z", "2026-12-24T15:00:00Z", "2026-12-27T17:00:00Z"].map((iso) => since(iso, now)), ["less than an hour ago", "1 hour ago", "12 hours ago", "3 days ago", "less than an hour ago"]);
});
