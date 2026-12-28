import assert from "node:assert/strict";
import { test } from "node:test";
import { blockOf, saidOf, shareTrained, trainedOf } from "../lib/architecture.ts";

const part = (parameters = 0, lora = 0, dora = 0) => ({ parameters, lora, dora });
const made = (kinds, parts, width = 2048) => ({ kinds, width, parts, parameters: Object.values(parts).reduce((sum, one) => sum + one.parameters, 0) });
const [conv, near, far] = ["conv", "sliding_attention", "full_attention"];
const LFM3 = { name: "LFM3 1.7B", architecture: made([conv, conv, far, conv, ...Array(5).fill([near, conv, far, conv]).flat()], {
  vocabulary: part(262144000), attention: part(115703808, 146432, 56320), convolution: part(218290176, 159744, 106496), feed_forward: part(1132462080, 700416, 417792), norms: part(201472),
}) };
const QWEN = { name: "Qwen3 1.7B", architecture: made(Array(28).fill(far), { vocabulary: part(311164928), attention: part(352321536, 401408, 172032), convolution: part(), feed_forward: part(1056964608, 688128, 401408), norms: part(123904) }) };
const SMALL = { name: "Qwen3 0.6B", architecture: made(Array(28).fill(far), { vocabulary: part(155582464), attention: part(176160768, 286720, 143360), convolution: part(), feed_forward: part(264241152, 344064, 200704), norms: part(65536) }, 1024) };
const how = (method, rank = 16) => ({ method, rank });

test("what is trained follows the method and the rank of the form", () => {
  assert.equal(trainedOf(LFM3.architecture, how("lora")), 16_105_472);
  assert.equal(trainedOf(LFM3.architecture, how("qlora", 32)), 2 * 16_105_472);
  assert.equal(shareTrained(LFM3.architecture, how("lora")), "an add-on of 0.9%");
  assert.equal(shareTrained(LFM3.architecture, how("full")), "all of it");
  assert.equal(trainedOf(LFM3.architecture, how("full")), LFM3.architecture.parameters);
});

test("DoRA says about, because only the weights tell which layers it leaves out", () => {
  assert.equal(shareTrained(LFM3.architecture, how("dora")), "an add-on of about 1.0%");
  assert.ok(trainedOf(LFM3.architecture, how("dora")) > trainedOf(LFM3.architecture, how("lora")));
});

test("the blocks add up to the model, without its vocabulary and its scales", () => {
  for (const { architecture } of [LFM3, QWEN, SMALL]) {
    const blocks = architecture.kinds.map((_, index) => blockOf(architecture, index, how("lora")));
    const { vocabulary, norms } = architecture.parts;
    const sum = (read) => blocks.reduce((all, block) => all + read(block.look) + read(block.feed), 0);
    assert.equal(Math.round(sum((one) => one.numbers)), architecture.parameters - vocabulary.parameters - norms.parameters);
    assert.equal(Math.round(sum((one) => one.trained)), trainedOf(architecture, how("lora")));
  }
});

test("the title compares the sizes and the blocks, in either order", () => {
  assert.deepEqual(saidOf(LFM3, QWEN), ["The same size, built differently", "LFM3 1.7B uses attention in 11 of 24 blocks. Qwen3 1.7B uses attention in all 28 blocks."]);
  assert.equal(saidOf(SMALL, QWEN)[0], "Qwen3 1.7B is 2.9 times bigger, built the same way");
  assert.equal(saidOf(QWEN, SMALL)[0], "Qwen3 1.7B is 2.9 times bigger, built the same way");
  assert.equal(saidOf(LFM3)[1], "11 use attention, to look far back. The other 13 only look at the last few pieces of text, which costs less.");
  assert.equal(saidOf(QWEN)[0], "28 blocks, one after the other");
});
