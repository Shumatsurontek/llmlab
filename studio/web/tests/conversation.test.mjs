import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

registerHooks({ resolve: (name, from, next) => next(/^\.\.?\/[^.]+$/.test(name) ? `${name}.ts` : name, from) });
const { aboutGroup, apart, callOf, isFar, merged, pieces, played, shownAt, speakerOf, steeringOf, triesOf } = await import("../lib/conversation.ts");

const agent = (name, way = "words", memory_gb = 2) => ({ id: name, name, animal: "owl", character: "", way, learned: "", made: "", talks: way === "words", memory_gb });
const [OTTO, MIRA, MOMO, DASH] = [agent("Otto"), agent("Mira"), agent("Momo", "emoji"), agent("Dash", "tool_call")];
const said = (place, seat, more = {}) => ({ place, seat, text: "One two three four", to: null, answers: null, ending: "done", piece: "", times: 0, seconds: 2, at: 100, chosen: "waited", note: "angle", told: "Say something new.", refused: [], ...more });
const LIMITS = { fewest: 2, agents: 4 };

test("the words of a message show one after the other, at the pace the studio gave it", () => {
  const message = said(0, 0);
  const total = pieces("words", message.text).length;
  assert.equal(total, 4);
  assert.deepEqual([99, 100, 100.6, 101.9, 300].map((now) => shownAt(message, total, now)), [0, 1, 2, 4, 4]);
  assert.equal(shownAt({ ...message, ending: "stopped" }, total, 100), 4, "a stop already cut it");
});

test("an emoji made of several signs is one piece", () => assert.equal(pieces("emoji", "👩‍🚀🇫🇷❤️").length, 3));

test("what arrives replaces what was known, and a pause can take the last message back", () => {
  const known = [said(0, 0), said(1, 1), said(2, 0)];
  const cut = said(1, 1, { text: "One two", ending: "stopped" });
  assert.deepEqual(merged(known, [cut], 2), [known[0], cut]);
  assert.deepEqual(merged(known, [], 2), known.slice(0, 2));
  assert.equal(merged(known, [known[2], said(3, 1)], 4).length, 4, "the last one known comes again, and isn't doubled");
});

test("whoever has words to come is the one who speaks, then whoever writes", () => {
  const writing = { place: 1, seat: 1, to: null, answers: null };
  assert.equal(speakerOf({ messages: [said(0, 0)], writing }, 101), 0);
  assert.equal(speakerOf({ messages: [said(0, 0)], writing }, 103), 1);
  assert.equal(speakerOf({ messages: [said(0, 0)], writing: null }, 103), null);
});

test("a conversation can be watched again from its first word", () => {
  const messages = [said(0, 0), said(1, 1)];
  const at = (now) => played(messages, 1000, now);
  assert.equal(at(1000.5).writing.seat, 0);
  assert.equal(at(1002).messages.length, 1);
  assert.equal(at(1004.5).writing.seat, 1);
  assert.equal(at(1010).over, true);
});

test("an answer to an older message is quoted, and one to a recent message is not", () => {
  assert.equal(isFar({ place: 9, answers: 4 }), true);
  assert.equal(isFar({ place: 9, answers: 5 }), false);
  assert.equal(isFar({ place: 5, answers: null }), false);
});

test("a disagreement that the studio asked for says so", () => {
  const told = "Disagree with Mira on one precise point, and say why.";
  const steering = steeringOf(said(3, 0, { note: "disagree", told, chosen: "named", refused: [{ seat: 0, text: "Same again", why: "repeat" }, { seat: 1, text: "", why: "nothing" }] }), [OTTO, MIRA]);
  assert.equal(steering.told, `The studio told Otto: “${told}”`);
  assert.match(steering.turn, /had just been named/);
  assert.deepEqual(steering.refused, [{ text: "Same again", why: "Otto repeated something already said" }]);
  assert.match(steeringOf(said(3, 0, { note: "ask" }), [OTTO]).told, /wrote the first word/);
  assert.match(steeringOf(said(3, 0), [MOMO]).told, /no instruction/);
});

test("the tries are counted with the one that was kept, and an agent with nothing to say isn't one", () => {
  assert.equal(triesOf(said(3, 0)), 1);
  assert.equal(triesOf(said(3, 0, { refused: [{ seat: 0, text: "Same again", why: "repeat" }, { seat: 0, text: "", why: "empty" }, { seat: 1, text: "", why: "nothing" }] })), 3);
});

test("two of a group never look alike, whatever they wore, and nobody changes without a reason", () => {
  const colors = ["blue", "straw", "brick", "cyan", "plum", "ochre", "cream", "lilac"];
  const close_colors = [["brick", "ochre"], ["plum", "cream"], ["cyan", "cream"], ["brick", "lilac"], ["blue", "plum"], ["straw", "cyan"], ["cyan", "lilac"], ["straw", "ochre"]];
  const wearing = (animals, worn) => apart(worn.map((color, place) => ({ color, animal: animals[place] })), { colors, close_colors }).map((one) => one.color);
  assert.deepEqual(wearing(["owl", "bird", "hedgehog", "hedgehog"], ["blue", "plum", "straw", "cream"]), ["blue", "plum", "straw", "cream"]);
  assert.equal(wearing(["hare", "hare"], ["straw", "cyan"])[0], "straw");
  const alike = (one, two) => one === two || close_colors.some((pair) => pair.includes(one) && pair.includes(two));
  const hares = Array(4).fill("hare");
  for (const a of colors) for (const b of colors) for (const c of colors) for (const d of colors) {
    const worn = wearing(hares, [a, b, c, d]);
    worn.forEach((one, place) => worn.slice(place + 1).forEach((two) => assert.ok(!alike(one, two), `${[a, b, c, d]} became ${worn}`)));
  }
});

test("a group that can't talk is told, and can still start. One that doesn't fit can't", () => {
  assert.deepEqual(aboutGroup([OTTO], LIMITS, null), { text: "Choose one more.", stops: true });
  assert.deepEqual(aboutGroup([MOMO, MOMO], LIMITS, null), { text: "Nobody here uses words. Expect only emoji, not a discussion.", stops: false });
  assert.equal(aboutGroup([MOMO, DASH], LIMITS, null).text, "Nobody here uses words. Expect emoji and actions, not a discussion.");
  assert.equal(aboutGroup([OTTO, MIRA, MOMO, DASH], LIMITS, 20).text, "", "a full group is not an error");
  const full = aboutGroup([OTTO, MIRA], LIMITS, 3);
  assert.equal(full.stops, true);
  assert.match(full.text, /need 4\.0 GB of memory and this Mac has 3\.0 GB free/);
});

test("a call is read with its values, and anything else is not a call", () => {
  assert.deepEqual(callOf('{"tool":"set_timer","arguments":{"minutes":7}}'), { tool: "set_timer", values: [["minutes", "7"]] });
  assert.equal(callOf("🍩"), null);
});
