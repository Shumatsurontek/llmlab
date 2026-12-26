# Studio

Fine-tune a small model from a local page: examples, training, tests, model file and chat, in one place.

Claude writes examples → automatic checks → **you approve them** → **you approve the price** → training on your Mac or
on Modal → GGUF file → scores → comparison with the original → Claude proposes the next version

A **version** is a trained model. A **run** is what makes it. Two use cases come with the studio: a model that answers
only with emoji, and one that turns a message into a tool call. You can make others from your own conversations.

The rest of this repository is written from scratch. The studio is not: it uses existing libraries, has its own
dependencies, and changes nothing outside `studio/`.

## Start

You need a Mac with an Apple chip, `uv` and `pnpm`.

```sh
studio/start --simulate
```

This opens the whole path at http://127.0.0.1:4600 with made-up examples, training and scores. It never calls Claude or
Modal, and keeps its data apart. For real runs, use `studio/start`. It also needs:

- `llama-server`, from llama.cpp or LM Studio.
- Claude Code, signed in, if Claude writes the examples.
- About 1 GB of training tools, installed at the first start, and the model you train (1.5 to 4.1 GB).
- The judge that scores answers, a 27B model. The page gives the command to download it.
- For Modal only: an account, connected with `uvx modal token new`.

The studio keeps running when you close the terminal. `studio/stop` stops it. Data and the log are in
`~/.llmlab-studio`, or in the folder that `STUDIO_HOME` names.

## Your own conversations

**New use case from traces**, in the menu at the top left, reads chat messages in JSONL (OpenAI or Anthropic shapes),
LangSmith exports, and session files of Claude Code and Codex. It masks private details, sets a test aside and makes
the use case.

- These conversations stay on your Mac: they never go to Claude or to Modal, and training runs here only.
- **Masking misses some names.** On 41 names in made-up messages it found 31. Read a few conversations before you train.
- It can learn tool calls and short labels, which code can score. Free text needs a judge that the studio doesn't have yet.
- OpenAI, Anthropic and Google limit training on their models' answers. The page names the terms that apply to your files.

## Saphira

Saphira, the squirrel, answers questions about your versions, scores and settings, and can fill in the form of the next
run. She runs on Claude. She never starts, spends, approves or deletes anything, and never sees a test message.

## Inside the model

**Models, Inside the model** shows what a training changed. Move a line over the blocks: those on one side keep their
training, the others are the original again, and each point is a real run on the messages kept aside. The right answer
and the agreed way to write it are two scores. It can't tell which blocks to train.
[How it is measured](docs/details.md#inside-the-model).

## What it costs

- **On your Mac: free.** Training, model file and scores took 7 to 18 minutes per version on an M5 Max.
- **On Modal: $0.05** for one training of LFM3 1.7B with LoRA, $0.16 for a full fine-tuning of LFM2.5 1.2B. The page shows the price first, and nothing starts without your
  click. The studio refuses any job that could pass $15 in total, runs one GPU job at a time, and never retries by
  itself. For a hard limit on Modal's side, set the **Workspace budget** at https://modal.com/settings/usage.
- **Claude uses your plan,** counted at API prices: about $0.90 to write and check 500 examples. Above $10 in total,
  the studio refuses new questions and new versions that need Claude.

## Results on emoji: the best prompt still wins

On 150 harder messages that no version was trained on. An answer counts when it is only emoji and has the right meaning.

| Set-up | Score | Likely between | Per answer |
| --- | --- | --- | --- |
| LFM3 1.7B, best prompt: examples, forced emoji, thinking | **80%** | 72% and 85% | 2.49 s |
| LFM3 1.7B, trained on 845 examples (version 3) | **71%** | 64% and 78% | 0.04 s |
| LFM2.5 1.2B, trained on 1,291 examples (version 18) | **71%** | 63% and 78% | 0.03 s |
| LFM3 1.7B, best prompt without thinking | 60% | 52% and 68% | 0.34 s |
| Qwen3 0.6B, trained on 1,250 examples (version 4) | 63% | 55% and 70% | 0.01 s |
| LFM2.5 1.2B, best prompt: examples, forced emoji | 56% | 48% and 64% | 0.08 s |
| Qwen3 0.6B, best prompt: forced emoji | 31% | 24% and 39% | 0.06 s |

- On LFM3, training loses to the best prompt by 8 points (range 0.3 to 16), a gap at the edge of what this test can
  show. It answers about 70 times faster. Two other versions, at 72%, are too close to call.
- On the two smaller models, training beats the best prompt of the same model: by 32 points on Qwen3 0.6B (range 22 to
  40), and by 15 on LFM2.5 1.2B (range 6 to 23).
- The proposals can help. Version 5 of LFM2.5 scored 54%. Claude proposed half the learning rate and new examples, and
  the next version scored 71%, a real gain. Both changed at once, in one training each, so we can't say which one helped.
- No training method did better than LoRA: over three trainings each, QLoRA and LoRA+ are too close to call. DoRA and
  full fine-tuning were tried once on LFM3. These were compared on messages kept aside, not on the tests.
- Training teaches the form, not the knowledge. Facts stay the weak point.

**The scoring rule changed after we saw the results.** On 26 December 2026 we found that the judge accepted some wrong
numbers, such as 9️⃣ for 99. A number must now be exactly the right one, for every set-up. This lowered the trained
versions by 1 to 2 points, left the best prompt at 80%, and turned version 3 from "too close to call" into a real loss.
The scores of that day under both rules are in [the details](docs/details.md#the-rule-that-changed-on-26-december-2026).

## Results on tool calls: training is ahead, and maybe not of thinking

One message in, one call out, among 7 tools. 120 frozen messages, compared by code. A call counts when every value is
right. One training of LFM3 1.7B on the 1,000 examples in this repository, 10 minutes on the Mac.

| Set-up | Score | Likely between | Valid call | Right content, in any form | Per answer |
| --- | --- | --- | --- | --- | --- |
| Trained | **95%** | 90% and 98% | 100% | 95% | 0.07 s |
| Best prompt: examples, forced format, thinking | 90% | 83% and 94% | 100% | 90% | 0.68 s |
| Best prompt without thinking | 81% | 73% and 87% | 100% | 81% | 0.11 s |
| Prompt only | 27% | 20% and 35% | 34% | 62% | 0.11 s |

- Against the best prompt, the gap is 5 points (range -1 to 11): it could be chance. The training answers 10 times faster.
- Against the best prompt without thinking, it is 14 points (range 7 to 21), a real gain.
- With the prompt only, the form hides what the model can do: 27% of calls score, but 62% have the right content. Against
  it, half of the 68 points gained are form. The content still rises by 33 points (range 24 to 42).
- An AI assistant wrote the test and the patterns behind the examples. This says nothing about long lists of tools or real
  traffic.

## Limits

- The results above are for two use cases, on short tests, in English and French. A gap under about 14 points can go
  unseen on the harder emoji test.
- A model judges the meaning, from the emoji alone. It gives 98% to the reference answers, so it is good but not perfect.
- Each row is one training. Another seed can move a score by a few points.
- Only a Mac with an Apple chip was tried. The page listens on 127.0.0.1 and has no accounts: don't expose it.
- The tests are public, so a model trained on this repository may already know them.

## Licences

The code is under the repository's MIT licence. Models are not included and keep their own licence. **LFM3 and LFM2.5
(LFM Open License 1.0) allow commercial use only below $10 million of yearly revenue**, and this also covers a version
you train from them. Qwen3 is under Apache 2.0. Data and fonts are listed in [NOTICES.md](NOTICES.md).

## More

[Details](docs/details.md): the pages, the command line, the training methods, how scores and gaps are judged, what
Claude can read, how traces are read, how to add a use case and change the look.

```sh
cd studio/server && uv run --frozen pytest -q
cd studio/web && pnpm install --frozen-lockfile && pnpm exec tsc --noEmit
```

The tests use the simulated trainer and can't reach Modal or Claude.
