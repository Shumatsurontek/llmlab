# Studio

Fine-tune a small model from a local page: examples, training, tests, model file and chat, in one place.

Claude writes examples → automatic checks → **you approve them** → **you approve the price** → training on your Mac or
on Modal → GGUF file → scores → comparison with the original → Claude proposes the next version

A **version** is a trained model. A **run** is what makes it. The first project is a model that answers only with
emoji. The rest of this repository is written from scratch. The studio is not: it uses existing libraries, has its own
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

## What it costs

- **On your Mac: free.** Training, model file and scores took 7 to 18 minutes per version on an M5 Max.
- **On Modal: $0.05** for one training of LFM3 1.7B. The page shows the price first, and nothing starts without your
  click. The studio refuses any job that could pass $15 in total, runs one GPU job at a time, and never retries by
  itself. For a hard limit on Modal's side, set the **Workspace budget** at https://modal.com/settings/usage.
- **Claude uses your plan,** counted at API prices: about $0.90 to write and check 500 examples. Above $4 in total,
  the studio refuses new questions and new versions that need Claude.

## Results: the best prompt still wins

On 150 harder messages that no version was trained on. An answer counts when it is only emoji and has the right meaning.

| Set-up | Score | Likely between | Per answer |
| --- | --- | --- | --- |
| LFM3 1.7B, best prompt: examples, forced emoji, thinking | **80%** | 72% and 85% | 2.49 s |
| LFM3 1.7B, trained on 845 examples (version 3) | **71%** | 64% and 78% | 0.04 s |
| LFM3 1.7B, best prompt without thinking | 60% | 52% and 68% | 0.34 s |
| Qwen3 0.6B, trained on 1,250 examples (version 4) | 63% | 55% and 70% | 0.01 s |
| Qwen3 0.6B, best prompt: forced emoji | 31% | 24% and 39% | 0.06 s |

- On LFM3, training loses to the best prompt by 8 points (range 0.3 to 16), a gap at the edge of what this test can
  show. It answers about 70 times faster. Two other versions, at 72%, are too close to call.
- On the smaller Qwen3 0.6B, training gains 32 points over its best prompt (range 22 to 40), but stays below LFM3.
- Training teaches the form, not the knowledge. Facts stay the weak point.

**The scoring rule changed after we saw the results.** On 26 December 2026 we found that the judge accepted some wrong
numbers, such as 9️⃣ for 99. A number must now be exactly the right one, for every set-up. This lowered the trained
versions by 1 to 2 points, left the best prompt at 80%, and turned version 3 from "too close to call" into a real loss.
The scores of that day under both rules are in [the details](docs/details.md#the-rule-that-changed-on-26-december-2026).

## Limits

- One project, two short tests, English and French. A gap under about 14 points can go unseen on the harder test.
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
Claude can read, how to add a project and change the look.

```sh
cd studio/server && uv run --frozen pytest -q
cd studio/web && pnpm install --frozen-lockfile && pnpm exec tsc --noEmit
```

The tests use the simulated trainer and can't reach Modal or Claude.
