import assert from "node:assert/strict";
import { test } from "node:test";
import { setTimeout as wait } from "node:timers/promises";
import { latest } from "../lib/latest.ts";

const slow = (value, ms = 20) => async () => { await wait(ms); return value; };
const broken = async () => { await wait(20); throw new Error("no answer"); };

test("a real name that arrives after the panel is closed is never shown", async () => {
  const shown = [], names = latest();
  const going = names.only(slow("a real name"), (name) => shown.push(name));
  names.forget();
  await going;
  assert.deepEqual(shown, []);
});

test("a slow name never replaces the one asked for after it", async () => {
  const shown = [], names = latest();
  await Promise.all([names.only(slow("first", 40), (name) => shown.push(name)), names.only(slow("second", 5), (name) => shown.push(name))]);
  assert.deepEqual(shown, ["second"]);
});

test("a name asked for after a close is shown", async () => {
  const shown = [], names = latest();
  names.forget();
  await names.only(slow("asked again"), (name) => shown.push(name));
  assert.deepEqual(shown, ["asked again"]);
});

test("a failure is told while the panel is open, and dropped once it is closed", async () => {
  const names = latest(), never = () => assert.fail("nothing to show");
  await assert.rejects(names.only(broken, never), /no answer/);
  const going = names.only(broken, never);
  names.forget();
  await going;
});
