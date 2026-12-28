# Results

The scores on emoji and tool calls come from the studio's own runs, on 26 and 27 December 2026. The tests are in this repository, in
[emoji](../projects/emoji/tests) and [tool-call](../projects/tool-call/tests), and no version was trained on them.
For these two, the best prompt was chosen on the same test, which helps the prompt and never the version.

Of the two known benchmarks, training wins clearly on [French requests](#french-requests-training-wins-twice), and not on
[SQL](#sql-no-format-wins-and-the-trained-model-is-faster).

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

**What it cost elsewhere: arithmetic, not school science.** The same seven models answered 200 questions of each, without
thinking. The ranges are for twelve gaps read together, a rule written before these scores.

| Set-up | School science | Arithmetic | Arithmetic, against the untrained model | Range |
| --- | --- | --- | --- | --- |
| Untrained | 85.1% | 80.0% | | |
| Answer alone, first training | 82.0% | 73.0% | -7.0 | -15.0 to 1.1 |
| Answer alone, second training | 84.9% | 66.5% | -13.5 | -22.6 to -4.1 |
| Plan, then answer, first training | 85.0% | 64.5% | -15.5 | -25.1 to -5.6 |
| Plan, then answer, second training | 82.5% | 67.0% | -13.0 | -22.0 to -3.7 |
| Answer, then plan | 85.0% | 38.5% (29 of 200 answers cut) | -41.5 | -52.1 to -30.1 |
| Conversation of four questions | 84.1% | 38.5% | -41.5 | -52.2 to -29.9 |

- **Five of the six trainings lost points in arithmetic.** For the sixth, no loss is shown under this rule, but its usual
  95% range, -12.4 to -1.4, is below zero too.
- In school science no loss is shown. A loss of up to 7 points could still go unseen.
- The habit of the SQL format comes back. After "conversation", 119 of 200 answers hold under 40 characters, often one
  calculation without its steps. After "answer, then plan", 79 of 200 write a list of tables, as in the plan of a query.
- Counting every cut answer as right, the five losses remain. The untrained model had none cut, the other versions 2 to 7.
- So use a version trained on SQL for SQL, and keep the untrained model for the rest.

## French requests: training wins, twice

A request in French goes in, one action and its values come out, among 60 actions. LFM3 1.7B learned from 3,591 requests of
MASSIVE, with LoRA and the studio's own settings for this use case, about 25 minutes on the Mac each time. The rule was
written before these scores. The test is 1,000 other requests, and an answer counts when the action and every value are
right.

| Set-up | Score | Likely between | Right action, in a valid call | Per answer |
| --- | --- | --- | --- | --- |
| Trained, first training | **60.5%** | 57% and 63% | 86% | 0.06 s |
| Trained, second training | **58.2%** | 55% and 61% | 85% | 0.06 s |
| Best prompt: examples, forced format, thinking | 22.7% | 20% and 25% | 57% | 0.89 s |
| Plain prompt | 13.5% | 12% and 16% | 31% | 0.11 s |

- **Against the best prompt, training wins 38 points (range 34 to 41), then 36 (range 32 to 39) with another seed.** It
  also answers about 14 times faster. The best prompt was chosen on 200 other requests, never on this test.
- Part of the gain is learning how the authors of MASSIVE label. With the names of the values forgiven, 35 and 33 points
  remain. This was looked at after the scores.
- No answer of the trained versions or of the best prompt was cut. 903 of the best prompt's 1,000 thoughts were stopped at
  512 tokens. More room was tried before, on 86 other requests, and no gain was shown.
- **What it cost elsewhere: school science.** On 200 questions, both versions lose 5 points (ranges 2 to 8), from 85%. In
  arithmetic no loss is shown: 86% untrained, then 87% and 89%.
- The prompt shows 8 examples and the training 3,591. A larger model, or a prompt that picks its examples for each request,
  wasn't tried. Published scores use all 2,974 requests of the test, so don't compare them with these.

## Protecting other skills: less is lost, but not enough to offer it

On 28 December 2026 we tried a remedy for these losses: 15% of the examples were general messages, answered by the original
model itself. Each training is compared with the same one without them. The rules were written before the scores.

| Model and task | Measured on | Original | Trained | Trained with general messages | Gain | 95% range |
| --- | --- | --- | --- | --- | --- | --- |
| LFM3 1.7B, French requests | School science, 2,157 questions | 83.5% | 79.3% | 80.5% | 1.2 | 0.6 to 1.9 |
| Qwen3 1.7B, emoji | Arithmetic, 400 questions | 81.2% | 67.5% | 76.5% | 9.0 | 4.5 to 13.8 |
| Qwen3 1.7B, emoji | Following instructions, 371 requests | 71.2% | 60.9% | 69.2% | 8.3 | 4.7 to 11.9 |

- **On LFM3 it missed its bar, so the studio doesn't offer it.** It gives back 29% of the loss (range 15% to 41%), and the rule
  asked for a third. School science stays 3.0 points below the original (range 2.5 to 3.6), instead of 4.3.
- **It takes longer:** 46 minutes of training on the Mac instead of 27, after 16 minutes to have the original answer.
- **On Qwen3 it met its rule,** in one training. The loss in arithmetic is smaller, not gone: 4.8 points (range 1.2 to 8.2).
- On the task itself no loss is shown, but the tests leave room for one: French goes from 60.5% to 59.0% (range -3.6 to 0.6),
  emoji from 72.3% to 71.0% (range -7.3 to 4.7).
- An earlier try, LFM2.5 1.2B on French labels, met its rule only in part: it still lost 3.6 points in reading French (range
  0.3 to 6.8).
- The trainings with general messages also read longer texts and take more steps, so this measures the whole recipe. Each
  was done once. The scripts aren't in this repository.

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

### Learning from its own mistakes

Does a model gain more from its own games, corrected by code, than from more perfect games? On 28 December 2026, Qwen3 1.7B
first learned 2,400 perfect games, then played 560 new ones and won 59% of them. Two versions went on from there:

- **Corrections** learned from 350 of its games where it had made a mistake, won or lost. [Code](../studies/corrected-games)
  puts the right calls after the mistake.
- **More games** learned from 333 new perfect games instead.

Both also learned the same 550 other perfect games, and as many tokens within 0.1%. All played the same 2,000 new games,
which aren't the 60 above, so don't compare the two tables.

| | Games won | Likely between | Calls per game | Training cost | Arithmetic | School science |
| --- | --- | --- | --- | --- | --- | --- |
| **First training, then corrections** | **95.4%** | 94.4% and 96.2% | 15.7 | $2.30 | 78.5% | 87.8% |
| First training, then more games | 83.8% | 82.1% and 85.3% | 15.7 | $1.51 | 75.5% | 87.8% |
| First training, with a guard | 83.6% | 81.9% and 85.2% | 20.5 | $1.06 | not tested | not tested |
| First training | 76.8% | 74.9% and 78.6% | 15.7 | $1.06 | 77.5% | 88.1% |
| Original | not tested | | | | 78.0% | 85.1% |

- **Corrections win 11.6 points more than more games** (range 9.8 to 13.4, or 7.8 to 15.4 with an allowance for the luck of a
  training). The rule was written before any score.
- **They also beat a guard,** by 11.8 points (range 10.0 to 13.6). A guard is code that refuses a repeated call and asks the
  model again, with no training. Two were added after we had seen games, one of them after a first look at 200 scored games.
  The table shows the better one.
- No loss is shown in arithmetic or school science. With 200 questions each, a loss under about 9 points in arithmetic could
  go unseen.
- **Equal tokens, not equal money:** corrections cost $0.79 more, because the model had to play first. The same money spent on
  more games wasn't tested.
- One task, and one training of each. Three playing settings were changed after 32 games had been seen, not for a score. In 38
  of the 350 corrected games, the right calls start after the point where a real game would have ended.
- Reinforcement learning was stopped after 5 timed steps, because too few would fit in its budget. It wasn't scored.

## Reading a graph: training helps a lot, and misses the bar

Can a small model turn a question into a path of relations, which [code](../studies/ontology-paths) then follows on a graph?
On 28 December 2026, Qwen3 1.7B learned this from 2,400 made-up examples in 14 worlds. The test is 300 questions in 10 other
worlds, and 90 of them have no answer in the graph. A question is won when the answers are exactly right.

| Set-up | Won | Likely between | With an answer in the graph | Without one | Per question | Weights |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.8 27B, best of three prompts | 209 of 300, 70% | 64% and 75% | 138 of 210 | 71 of 90 | 1.71 s | 17.9 GB |
| **Qwen3 1.7B, trained** | **198 of 300, 66%** | 60% and 71% | 125 of 210 | 73 of 90 | 0.10 s | 1.8 GB |
| Qwen3 4B, best of three prompts | 88 of 300, 29% | 24% and 35% | 30 of 210 | 58 of 90 | 0.30 s | 4.3 GB |
| Qwen3 1.7B, best of three prompts | 78 of 300, 26% | 21% and 31% | 2 of 210 | 76 of 90 | 0.11 s | 1.8 GB |

- **It missed its bar.** It needed 255 of 300 and won 198. The 27B is under that bar too, so no model tested here reads a
  graph reliably from free sentences.
- **An easier set had raised hopes.** On 60 questions in other worlds, written by Claude Opus 5.6 like many of the training
  sentences, the trained model and the 27B won 53 each. On new worlds and sentences by another maker's model, both fell. So
  test on something that the writer of the training examples didn't write.
- **Training still taught it a lot:** 40 points more than its own best prompt (range 33 to 46). Always answering "missing" would
  win 90 of the 300, more than either untrained small model.
- Against the 27B, the gap is -3.7 points (range -10.2 to 3.0): the test doesn't tell which one is better.
- **Don't use it where an answer must be right without a check.** Of the 167 answers it gives, 42 are wrong. In 53 of its 102
  losses, it says that a link is missing when it exists.
- **What it cost elsewhere:** 12.5 points in arithmetic (range 5.8 to 18.9), on 200 questions. No loss is shown in school
  science.
- If a large model already runs the flow, it can write the path itself, and only the code that walks the graph is needed.
  Claude Opus 5.6 won 60 of 60 on the easier set, but this is a best case: one chat, on sentences that Claude had written.
- `gpt-6-luna` wrote the worlds and the 300 sentences of the test. The training sentences come from Claude Opus 5.6 (698),
  Qwen3.8 27B (429), which is also in the table, and code, for the rest.
- The bar was set before the test. The rule was amended three times, each time before any model answered it.
- One training, for $0.77 at Modal. The sentences come from models, not people, with 12 relations in each world, 4 links and two
  named things at most. The untrained file weighs 2.2 GB here, only because it stores its word table twice.

## Agents that talk together

Three conversations of 100 messages on 27 and 28 December 2026, between the same four agents: three originals that talk and one
version trained on tool calls. What is counted was written before each run, and each ran once.

An invented fact is said as already true, and neither the subject nor the messages before give it. The table counts those that
another agent then takes as true, such as a second, large oven when the subject says there is one small oven.

| Invented facts taken up | Messages 1 to 50 | Messages 51 to 100 |
|---|---|---|
| A dinner for twelve | 0 | 5 |
| A bike shed that leaks | 1 | 4 |
| A library that may close | 4 | 3 |

- **They invent, then believe each other.** In two conversations of three it comes mostly after 50 messages. The library shows
  that it can start sooner.
- **They circle or drift.** The dinner spends about 30 messages mostly on an oven's temperature. In the library, three of messages
  36 to 87 name the library, its staff or its desk. The dinner and the shed end without a decision. This was seen, not
  planned as a count.
- **One of the studio's own instructions made them invent.** This was tried on single messages, from 19 saved moments. Asked
  for "a place, a number, a price or an hour", agents stated something nobody had told them in 14 of 57 messages. Asked what
  they would do or bring, in 0 of 57. The second wording is the one in use. Whole conversations show no gain from it: the library
  ran with it and has the most invented facts.
- **Another wording failed and was dropped.** Sending them back to an earlier idea made them circle more: 21 messages of 100
  brought nothing new, against 10. On invented facts taken up, two readers disagreed: from 4 to 2 for one, from 2 to 3 for
  the other.

**What it doesn't show.** One reader counted the table, and also wrote the engine. Some facts are close calls: counted more
strictly or more loosely, the second half of the library goes from 1 to 6. The 14, the 0, the 21 and the 10 are a second reader's,
who could guess which wording was which in the first of these two tests. The saved moments come from a few conversations,
mostly these three. The dinner and the shed ran with the older instruction and with a rule that called them back to the
subject, since removed, so the library isn't a clean comparison with them. No trained version that talks in words was in
these groups, so this says nothing about what fine-tuning changes in a conversation.

## Agents that act: no group beats one model alone

Does a job go better when one model plans, and a version trained on [French requests](#french-requests-training-wins-twice)
makes the calls? On 28 December 2026, LFM3 1.7B got 120 made-up requests in French, for a made-up house with 12 actions: 40
each of one, two and three steps. A request counts when the house ends exactly as asked and the answer holds the fact asked
for. The requests, the prompts to try and the rule were frozen before the first run.

| Set-up | Done | Against one model alone | 95% range | Time per request |
| --- | --- | --- | --- | --- |
| **One model alone, untrained** | **61.7%** | | | 14.0 s |
| Group, calls by the first training | 55.8% | -5.8 | -17.5 to 5.8 | 21.1 s |
| Group, calls by the second training | 45.8% | -15.8 | -27.5 to -4.2 | 22.1 s |
| Group, all untrained | 50.8% | | | 36.5 s |

- **By the rule, the group is useless here:** it had to win by 12 points, and both ranges end below that. For the first
  training, this doesn't show that the group is worse.
- **The planner costs points.** On the 40 requests of one step, the first training does 34 without a planner and 25 with one.
- **The trained version stumbles on alarms.** Given the right steps, it does 56 of the 60 requests without an alarm, against 47
  for the original, but 26 of the 60 with one, against 40. The likely cause is our wording of those steps, which its examples
  never use.
- **The last message can't be trusted.** Nearly every failed request is still announced as done.
- One person wrote the requests, the house, the prompts and the count. A fault in the house may have cost the groups one or two
  requests, which doesn't change the verdict. The planner is untrained, so a better one could do more. The requests and the
  script aren't in this repository.

## Limits

- The results on emoji and tool calls come from short tests, in English and French. A gap under about 14 points can go
  unseen on the harder emoji test.
- A model judges the meaning, from the emoji alone. It gives 98% to the reference answers, so it is good but not perfect.
- Each trained row is one training. Another seed can move a score by a few points.
- LFM3 1.7B versions for emoji, French requests and tool calls were trained with slightly wrong word positions, since
  corrected. On French requests, one training with the right ones shows no sure difference: 60.7% against 60.5% (gap between
  -1.0 and 1.4 points). Emoji and tool calls were not measured again.
- The tests are public, so a model trained on this repository may already know them.
