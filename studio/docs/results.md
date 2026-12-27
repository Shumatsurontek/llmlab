# Results

The scores on emoji and tool calls come from the studio's own runs, on 26 and 27 December 2026. The tests are in this repository, in
[emoji](../projects/emoji/tests) and [tool-call](../projects/tool-call/tests), and no version was trained on them.
For these two, the best prompt was chosen on the same test, which helps the prompt and never the version.

Of the two known benchmarks, [SQL](#sql-no-format-wins-and-the-trained-model-is-faster) has a first result, and French
requests have none yet.

## Emoji: on LFM3, the best prompt still wins

On 150 harder messages that no version was trained on. An answer counts when it is only emoji and has the right meaning.

| Set-up | Score | Likely between | Per answer |
| --- | --- | --- | --- |
| LFM3 1.7B, best prompt: examples, forced emoji, thinking | **80%** | 72% and 85% | 2.49 s |
| LFM3 1.7B, trained on 845 examples (version 3) | **71%** | 64% and 78% | 0.04 s |
| LFM2.5 1.2B, trained on 1,291 examples (version 18) | **71%** | 63% and 78% | 0.03 s |
| Qwen3 1.7B, trained on 1,376 examples (version 19) | 65% | 57% and 72% | 0.02 s |
| Qwen3 0.6B, trained on 1,250 examples (version 4) | 63% | 55% and 70% | 0.01 s |
| LFM3 1.7B, best prompt without thinking | 60% | 52% and 68% | 0.34 s |
| LFM2.5 1.2B, best prompt: examples, forced emoji | 56% | 48% and 64% | 0.08 s |
| Qwen3 1.7B, best prompt: examples, forced emoji | 53% | 45% and 60% | 0.10 s |
| Qwen3 0.6B, best prompt: examples, forced emoji, thinking | 41% | 33% and 49% | 0.30 s |

- On LFM3, training loses to the best prompt by 8 points (range 0.3 to 16), a gap at the edge of what this test can
  show. It answers about 70 times faster. Two other versions, at 72%, are too close to call.
- On the three others, training beats the best prompt of the same model: by 22 points on Qwen3 0.6B (range 13 to 31), 15
  on LFM2.5 1.2B (range 6 to 23) and 12 on Qwen3 1.7B (range 2 to 22).
- **The scores of versions 18 and 19 may be flattered.** 41 of the examples of each, and the settings of version 18, come
  from a proposal of Claude that had read scores by type on these tests. We found this on 27 December 2026: Claude and
  Saphira now only read the messages kept aside, and the studio refuses the older proposals. So the 17 points that version
  18 gained over version 5 don't prove that the proposals help.
- No training method did better than LoRA: over three trainings each, QLoRA and LoRA+ are too close to call. DoRA and
  full fine-tuning were tried once on LFM3. These were compared on messages kept aside, not on the tests.
- Training teaches the form, not the knowledge. Facts stay the weak point.

**The scoring rule changed after we saw the results.** On 26 December 2026 we found that the judge accepted some wrong
numbers, such as 9️⃣ for 99. A number must now be exactly the right one, for every set-up. This lowered the trained
versions by 1 to 2 points, left the best prompt at 80%, and turned version 3 from "too close to call" into a real loss.
The scores of that day under both rules are in [the details](details.md#the-rule-that-changed-on-26-december-2026).

## Tool calls: a gain, and what it can cost

One message in, one call out, among 7 tools. 120 frozen messages, compared by code. A call counts when every value is
right. One training of LFM3 1.7B with LoRA on the 1,000 examples in this repository, 10 minutes on the Mac.

| Set-up | Score | Likely between | Valid call | Right content, in any form | Per answer |
| --- | --- | --- | --- | --- | --- |
| Trained | **95%** | 90% and 98% | 100% | 95% | 0.07 s |
| Best prompt: examples, forced format, thinking | 90% | 83% and 94% | 100% | 90% | 0.68 s |
| Best prompt without thinking | 81% | 73% and 87% | 100% | 81% | 0.11 s |
| Plain prompt | 27% | 20% and 35% | 34% | 62% | 0.11 s |

- Against the best prompt, the gap is 5 points (range -1 to 11): it could be chance. The training answers 10 times faster.
- Against the best prompt without thinking, it is 14 points (range 7 to 21), a real gain.
- With the plain prompt, the form hides what the model can do: 27% of calls score, but 62% have the right content. Against
  it, half of the 68 points gained are form. The content still rises by 33 points (range 24 to 42).
- **After a full fine-tuning, a model can score much lower elsewhere.** On Qwen3 0.6B it reached 81%, against 67% for the
  best prompt (gap 14 points, range 4 to 24). On 200 general questions, each asked once, the same model fell from 73% to 31%, where guessing gives 25%. The
  LoRA version of LFM3 shows no sure loss. Models and methods differ, so this doesn't prove that the method is the cause.
- An AI assistant wrote the test and the patterns behind the examples. This says nothing about long lists of tools or real
  traffic.

## SQL: no format wins, and the trained model is faster

Does it help a small model to learn a plan beside the SQL, or several questions at once? Qwen3 1.7B learned the same 1,500
Spider questions in four formats, with LoRA, and read one million tokens each time. The rule was written before any score.
The test is 972 questions on 19 databases that no example uses. Both queries are run, and their rows compared.

| Set-up | Score | Queries that run | Per answer |
| --- | --- | --- | --- |
| Untrained, best prompt: examples, forced format, thinking | 61.8% | 87% | 1.53 s |
| Answer alone, first training | 63.5% | 87% | 0.08 s |
| Answer alone, second training | 64.7% | 89% | 0.08 s |
| Plan, then answer, first training | 64.0% | 92% | 0.14 s |
| Plan, then answer, second training | 64.3% | 92% | 0.13 s |
| Answer, then plan | 61.4% | 86% | 0.13 s |
| Conversation of four questions | 57.4% | 80% | 0.09 s |

| Gap | Points | 95% range |
| --- | --- | --- |
| Answer alone, against plan then answer | -0.1 | -5.1 to 5.0 |
| Answer alone, against the untrained model | 2.3 | -2.4 to 7.0 |
| Plan then answer, against the untrained model | 2.3 | -3.8 to 8.4 |
| Answer then plan, against answer alone | -2.7 | -6.5 to 1.1 |
| Conversation, against answer alone | -6.7 | -10.8 to -2.5 |

- **By the rule, no format is advised.** The best two are too close to tell apart, and neither clearly beats the best
  prompt. The ranges count the choice of databases and the luck of each training.
- **The practical gain is speed:** the answer alone replies about 19 times faster than the best prompt. This doesn't show
  that their scores are equal: the ranges leave room for several points either way.
- The conversation format scores lower than the answer alone, but it was trained once, like "answer, then plan".
- The best prompt was chosen on 496 other questions, never on this test.
- It cost $4.01 at Modal, for six trainings and one that was stopped. The script that ran them isn't in this repository.
- This is one model on one task. Published Spider scores use 1,034 questions, so don't compare them with these.

## A game with tools

Qwen3 1.7B learned one crafting game by copying a perfect player: it wins 65 of 73 games, against 4 with the best prompt of
the same model. One training, one seed, done outside the studio.

The studio then trained the same model itself, from 1,000 of those games. On 60 other games made by code:

| | Games won | 95% range |
|---|---|---|
| Original | 5 of 60 | 4% to 18% |
| **Trained by the studio** | **46 of 60** | 65% to 86% |
| Trained outside the studio | 55 of 60 | 82% to 96% |

- The bar was 45 games, set before the training, so it passed by one game. Training adds 68 points, 95% range 53 to 79.
- The weak point is the deepest recipes: 6 of 15 won.
- It scores 15 points lower than the version trained outside, 95% range 3 to 26. That one learned from 3,000 games once,
  this one from 1,000 games three times, so this doesn't tell whether the trainer or the data is the cause.
- On 200 general questions it went from 171 to 177, so no loss was seen there.

[What it shows, and what it doesn't](details.md#a-game-with-tools).

## Limits

- The results on emoji and tool calls come from short tests, in English and French. A gap under about 14 points can go
  unseen on the harder emoji test.
- A model judges the meaning, from the emoji alone. It gives 98% to the reference answers, so it is good but not perfect.
- Each trained row is one training. Another seed can move a score by a few points.
- The tests are public, so a model trained on this repository may already know them.
